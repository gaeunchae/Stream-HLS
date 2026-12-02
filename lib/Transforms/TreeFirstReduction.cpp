/*
 * Tree-first reduction for pipelined accumulation loops.
 *
 * Stream-HLS emits an unrolled reduction as U updates of the same accumulator
 * element inside one pipeline iteration:
 *
 *   for r in 0..U:                      // unrolled point loop (reduction)
 *     if (k == 0) acc[i] = init;
 *     acc[i] = acc[i] + p(r);           // p(r) = a(r) * b(r)
 *     if (k == K-1) out.write(acc[i]);
 *
 * Vitis HLS balances acc + p(0) + ... + p(U-1) into a tree over U+1 leaves, so
 * the loop-carried path through acc[i] holds ceil(log2(U+1)) adds and the
 * recurrence bound is RecMII = ceil(lat * ceil(log2(U+1)) / D). This pass
 * moves the unrolled reduction loops innermost, unrolls them, sums the U
 * products in an explicit balanced tree and updates the accumulator once:
 *
 *   s = tree(p(0), ..., p(U-1));
 *   old = first ? init : acc[i];
 *   acc[i] = old + s;
 *   if (last) out.write(acc[i]);
 *
 * so the loop-carried path holds one add (RecMII = ceil(lat / D)). The node
 * function gets `hls.expression_balance_off` so that HLS keeps the association.
 *
 * Preconditions checked per pipelined loop (otherwise the loop is left alone):
 *  - the loops nested in it are perfectly nested, have constant bounds, step 1;
 *  - exactly one accumulation `store(addf(load(M[idx]), p), M[idx])`, and no
 *    other access to M except an optional init `if(c0) store(init, M[idx])`
 *    before it and an optional final `if(c1) { load(M[idx]) ... }` after it;
 *  - c0 holds only at the first and c1 only at the last iteration of the
 *    reduction point loops (checked by enumerating the condition operands);
 *  - every stream read in the loop body is indexed by all reduction point loops.
 *
 * Partial accumulators (P > 1). When the recurrence distance D (pipeline
 * iterations between two updates of one accumulator element) is still below
 * the latency of that one add, the pass also splits the accumulator into P
 * partial accumulators. The innermost pipelined reduction loop r* (trip X) is
 * strip-mined into kk (ceil(X/P) passes) and p (P lanes, kept in order, the
 * last pass guarded when P does not divide X), and the update becomes
 *
 *   acc2[idx][p] = (kk == 0 ? init : acc2[idx][p]) + s;   // distance P * D
 *   fin[idx][p]  = acc2[idx][p];                          // shadow copy
 *   if (last) out.write(sum over p of fin[idx][p]);       // P-way merge tree
 *
 *  - P comes from the optimizer (`hls.partials` on the pipelined loop, set by
 *    the DFG cost model under STREAMHLS_RECII_P); without it, the
 *    `partial-latency` option picks the smallest power of two with
 *    P * D >= latency.
 *  - The P dim is the innermost, unpartitioned dim of acc2, and acc2 gets
 *    `hls.dep_distance` = P * D, emitted as an HLS dependence pragma: HLS cannot
 *    derive the distance itself once the accumulator is partitioned across
 *    lanes (measured II 6 instead of 1).
 *  - The merge reads the shadow copy `fin` (P dim fully partitioned, no
 *    pragma), so that HLS still orders it after the latest updates; merging
 *    from acc2 under the pragma gave wrong RTL results.
 *  - Accumulator contraction: when every loop above r* is a non-reduction
 *    (output tile) loop, an output tile is fully reduced before those loops
 *    advance, so acc2/fin are indexed without their IVs and sized for the
 *    outputs in flight only (k3mm: 7,680 -> 740 BRAM).
 *
 * Code map: analyze() checks one pipelined loop and fills a Candidate;
 * stripMine() splits r* for P > 1; rewrite() emits the product slice for every
 * reduction iteration, the balanced tree (treeSum), the single accumulator
 * update and the final merge. Attributes read: `hls.partials`. Attributes
 * written: `hls.expression_balance_off` (function), `hls.dep_distance`
 * (accumulator alloc); both are turned into pragmas by EmitVivadoHLS.cpp.
 */
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "streamhls/Dialect/Dataflow/Dataflow.h"
#include "streamhls/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/Support/Debug.h"
#include <tuple>

using namespace mlir;
using namespace streamhls;
using namespace dataflow;
using namespace mlir::affine;

#define DEBUG_TYPE "streamhls-tree-first-reduction"

namespace {

static bool sameAccess(AffineLoadOp load, AffineStoreOp store) {
  if (load.getMemRef() != store.getMemRef() ||
      load.getAffineMap() != store.getAffineMap())
    return false;
  auto lo = load.getMapOperands(), so = store.getMapOperands();
  return std::equal(lo.begin(), lo.end(), so.begin(), so.end());
}

// Does the integer set, evaluated at every point of its operands' loop
// domains, hold only where every operand in `fixed` equals the given value?
// Returns false if an operand is not an IV of a constant-bound loop or the
// domain is too large to enumerate.
static bool holdsOnlyAt(AffineIfOp ifOp, const DenseMap<Value, int64_t> &fixed) {
  auto set = ifOp.getIntegerSet();
  auto operands = ifOp.getOperands();
  SmallVector<int64_t> lb, ub;
  uint64_t points = 1;
  for (auto v : operands) {
    auto loop = getForInductionVarOwner(v);
    if (!loop || !loop.hasConstantBounds() || loop.getStep() != 1)
      return false;
    lb.push_back(loop.getConstantLowerBound());
    ub.push_back(loop.getConstantUpperBound());
    points *= std::max<int64_t>(1, ub.back() - lb.back());
    if (points > (1u << 22))
      return false;
  }
  unsigned nDims = set.getNumDims();
  if (set.getNumSymbols() != 0 || nDims != operands.size())
    return false;
  SmallVector<int64_t> cur(lb.begin(), lb.end());
  while (true) {
    bool holds = true;
    for (unsigned c = 0; c < set.getNumConstraints() && holds; c++) {
      auto map = AffineMap::get(nDims, 0, set.getConstraint(c));
      SmallVector<Attribute> attrs;
      for (auto x : cur)
        attrs.push_back(IntegerAttr::get(IndexType::get(ifOp.getContext()), x));
      SmallVector<Attribute> res;
      if (failed(map.constantFold(attrs, res)) || res.size() != 1)
        return false;
      int64_t val = res[0].cast<IntegerAttr>().getInt();
      holds = set.isEq(c) ? val == 0 : val >= 0;
    }
    if (holds)
      for (unsigned i = 0; i < operands.size(); i++) {
        auto it = fixed.find(operands[i]);
        if (it != fixed.end() && it->second != cur[i])
          return false;
      }
    // next point
    unsigned d = 0;
    for (; d < cur.size(); d++) {
      if (++cur[d] < ub[d])
        break;
      cur[d] = lb[d];
    }
    if (d == cur.size())
      break;
  }
  return true;
}

// Replace the dims of `set` bound to IVs in `fixed` by constants and the dims
// bound to values in `repl` by other values; returns the new set and fills
// `newOperands` with the remaining operands.
static IntegerSet substituteSet(AffineIfOp ifOp, const DenseMap<Value, int64_t> &fixed,
                                const IRMapping &map, SmallVectorImpl<Value> &newOperands,
                                const DenseMap<Value, Value> &repl = {}) {
  auto set = ifOp.getIntegerSet();
  auto ctx = ifOp.getContext();
  SmallVector<AffineExpr> dimRepl;
  unsigned next = 0;
  for (auto v : ifOp.getOperands()) {
    auto it = fixed.find(v);
    if (it != fixed.end()) {
      dimRepl.push_back(getAffineConstantExpr(it->second, ctx));
    } else {
      dimRepl.push_back(getAffineDimExpr(next++, ctx));
      auto r = repl.find(v);
      newOperands.push_back(r != repl.end() ? r->second : map.lookupOrDefault(v));
    }
  }
  return set.replaceDimsAndSymbols(dimRepl, {}, next, 0);
}

// One pipelined accumulation loop accepted by analyze(), with everything
// rewrite() needs.
struct Candidate {
  AffineForOp pipe;
  SmallVector<AffineForOp> points;  // perfectly nested loops inside `pipe`
  AffineStoreOp store;
  AffineLoadOp load;
  arith::AddFOp add;
  Value product;
  AffineIfOp initIf, finalIf;
  Value initValue;
  SmallVector<AffineForOp> red, keep;  // reduction / non-reduction point loops
  // partial accumulators: strip-mine the innermost pipelined reduction loop
  // `rstar` by P and index the accumulator by the strip IV
  AffineForOp rstar;
  int64_t rstarTrip = 0;
  int64_t P = 1;
  int64_t D = 1;  // pipeline iterations between two visits of r* (loops inside it)
  // loops above r* (all non-reduction when `contract`): an output tile is fully
  // reduced before they advance, so the partial accumulators need storage for
  // the outputs in flight only (index without these IVs)
  SmallVector<AffineForOp> outer;
  bool contract = false;
};

// Check the preconditions listed at the top of the file for the pipelined
// loop `pipe` and fill `c`: the perfectly nested point loops, the accumulation
// (load, addf, store), the init/final conditionals, the reduction loops, and,
// if partial accumulators apply, r*, P, D and whether the storage can be
// contracted. Returns false (loop left unchanged) when a check fails or there
// is nothing to do (U = 1 and P = 1).
static bool analyze(AffineForOp pipe, Candidate &c, unsigned partialLatency, unsigned maxPartials,
                    unsigned partialThreshold) {
  c.pipe = pipe;
  AffineForOp cur = pipe;
  while (true) {
    auto &ops = cur.getBody()->getOperations();
    if (ops.size() == 2 && isa<AffineForOp>(ops.front())) {
      cur = cast<AffineForOp>(ops.front());
      if (!cur.hasConstantBounds() || cur.getStep() != 1)
        return false;
      c.points.push_back(cur);
    } else {
      break;
    }
  }
  if (c.points.empty())
    return false;
  Block *body = c.points.back().getBody();
  // the accumulation
  for (auto &op : *body)
    if (auto st = dyn_cast<AffineStoreOp>(op))
      if (auto add = st.getValueToStore().getDefiningOp<arith::AddFOp>())
        for (unsigned k = 0; k < 2; k++)
          if (auto ld = add->getOperand(k).getDefiningOp<AffineLoadOp>())
            if (ld->getBlock() == body && sameAccess(ld, st)) {
              if (c.store)
                return false;  // more than one accumulation
              c.store = st;
              c.load = ld;
              c.add = add;
              c.product = add->getOperand(1 - k);
            }
  if (!c.store || !c.add->hasOneUse() || !c.load->hasOneUse())
    return false;
  Value M = c.store.getMemRef();
  // init / final conditionals and other uses of M
  for (auto &op : *body) {
    if (&op == c.store.getOperation() || &op == c.load.getOperation())
      continue;
    bool touches = false;
    op.walk([&](Operation *inner) {
      for (auto v : inner->getOperands())
        if (v == M)
          touches = true;
    });
    if (!touches)
      continue;
    auto ifOp = dyn_cast<AffineIfOp>(op);
    if (!ifOp || ifOp.hasElse() || ifOp.getNumResults() != 0)
      return false;
    auto &then = ifOp.getThenBlock()->getOperations();
    if (op.isBeforeInBlock(c.load) && !c.initIf && then.size() == 2) {
      auto st = dyn_cast<AffineStoreOp>(then.front());
      if (!st || st.getMemRef() != M || st.getAffineMap() != c.store.getAffineMap() ||
          !std::equal(st.getMapOperands().begin(), st.getMapOperands().end(),
                      c.store.getMapOperands().begin(), c.store.getMapOperands().end()))
        return false;
      auto def = st.getValueToStore();
      if (def.getParentBlock() == body || (def.getDefiningOp() && body->getParentOp()->isAncestor(def.getDefiningOp())))
        return false;
      c.initIf = ifOp;
      c.initValue = def;
    } else if (c.store->isBeforeInBlock(&op) && !c.finalIf) {
      // only loads of M[idx] inside
      bool ok = true;
      ifOp.walk([&](Operation *inner) {
        for (auto v : inner->getOperands())
          if (v == M) {
            auto ld = dyn_cast<AffineLoadOp>(inner);
            if (!ld || ld.getAffineMap() != c.store.getAffineMap() ||
                !std::equal(ld.getMapOperands().begin(), ld.getMapOperands().end(),
                            c.store.getMapOperands().begin(), c.store.getMapOperands().end()))
              ok = false;
          }
      });
      if (!ok)
        return false;
      c.finalIf = ifOp;
    } else {
      return false;
    }
  }
  // the product must not depend on the accumulator
  SmallVector<Operation *> stack;
  if (auto d = c.product.getDefiningOp())
    stack.push_back(d);
  while (!stack.empty()) {
    auto d = stack.pop_back_val();
    if (d == c.load.getOperation())
      return false;
    for (auto v : d->getOperands())
      if (auto dd = v.getDefiningOp())
        if (dd->getBlock() == body)
          stack.push_back(dd);
  }
  // reduction point loops
  auto idx = c.store.getMapOperands();
  int64_t U = 1;
  for (auto l : c.points) {
    int64_t trip = l.getConstantUpperBound() - l.getConstantLowerBound();
    if (trip > 1 && llvm::find(idx, l.getInductionVar()) == idx.end()) {
      c.red.push_back(l);
      U *= trip;
    } else {
      c.keep.push_back(l);
    }
  }
  if (U > 4096)
    return false;
  bool treeNeeded = U >= 2;
  // partial accumulators when the recurrence distance D is below the latency
  // of one accumulation (after tree-first): find the pipelined (flattened)
  // nest above the point loops and its innermost reduction loop r*
  // `hls.partials` on the pipelined loop is the optimizer's choice
  // (STREAMHLS_RECII_P) and overrides the latency-based rule below.
  int64_t forcedP = -1;
  if (auto a = pipe->getAttrOfType<IntegerAttr>("hls.partials"))
    forcedP = a.getInt();
  if ((forcedP >= 2 || (forcedP < 0 && partialLatency > 0)) && c.initIf && c.finalIf &&
      c.store.getMemRef().getDefiningOp<memref::AllocOp>()) {
    SmallVector<AffineForOp> chain{pipe};
    while (auto parent = dyn_cast<AffineForOp>(chain.front()->getParentOp())) {
      if (parent.getBody()->getOperations().size() != 2)
        break;
      chain.insert(chain.begin(), parent);
    }
    int rpos = -1;
    for (int i = (int)chain.size() - 1; i >= 0; i--) {
      auto l = chain[i];
      if (!l.hasConstantBounds() || l.getStep() != 1)
        continue;
      int64_t trip = l.getConstantUpperBound() - l.getConstantLowerBound();
      if (trip > 1 && llvm::find(idx, l.getInductionVar()) == idx.end()) {
        rpos = i;
        break;
      }
    }
    if (rpos >= 0 && chain[rpos].getConstantLowerBound() == 0) {
      int64_t D = 1;
      for (unsigned i = rpos + 1; i < chain.size(); i++)
        D *= chain[i].getConstantUpperBound() - chain[i].getConstantLowerBound();
      if (forcedP >= 2 || D < (int64_t)std::min(partialLatency, partialThreshold)) {
        int64_t need = (partialLatency + D - 1) / D, P = 1;
        while (P < need && P < (int64_t)maxPartials) P *= 2;
        if (forcedP >= 2)
          P = forcedP;
        // P need not divide the trip count: the last kk pass is guarded
        int64_t trip = chain[rpos].getConstantUpperBound();
        while (P > 1 && P > trip) P /= 2;
        if (P >= 2) {
          c.P = P;
          c.D = D;
          c.rstar = chain[rpos];
          c.rstarTrip = trip;
          c.contract = true;
          for (int i = 0; i < rpos; i++) {
            c.outer.push_back(chain[i]);
            if (llvm::find(idx, chain[i].getInductionVar()) == idx.end())
              c.contract = false;  // a reduction loop outside r*: partials live across sweeps
          }
          // the chain must start at the node's outermost loop
          if (!chain.empty() && isa<AffineForOp>(chain.front()->getParentOp()))
            c.contract = false;
        }
      }
    }
  }
  if (forcedP >= 2 && c.P == 1)
    llvm::errs() << "tree-first: warning: the optimizer chose P=" << forcedP
                 << " but this loop does not admit partial accumulators\n";
  if (!treeNeeded && c.P == 1)
    return false;
  // Moving the reduction loops innermost keeps the relative order of the
  // other loops, so the reads of one stream stay in order iff every stream
  // read is indexed by every reduction point loop.
  bool readsOk = true;
  body->walk([&](Operation *op) {
    if (op->getName().getStringRef().starts_with("dataflow.") &&
        op->getName().getStringRef().contains("read")) {
      for (auto l : c.red)
        if (llvm::find(op->getOperands(), l.getInductionVar()) == op->getOperands().end())
          readsOk = false;
    }
  });
  if (!readsOk)
    return false;
  // init only at the first, final only at the last reduction iteration
  DenseMap<Value, int64_t> first, last;
  SmallVector<AffineForOp> mustCover(c.red.begin(), c.red.end());
  if (c.P > 1)
    mustCover.push_back(c.rstar);
  for (auto l : mustCover) {
    first[l.getInductionVar()] = l.getConstantLowerBound();
    last[l.getInductionVar()] = l.getConstantUpperBound() - 1;
  }
  auto covers = [&](AffineIfOp ifOp) {
    for (auto l : mustCover)
      if (llvm::find(ifOp.getOperands(), l.getInductionVar()) == ifOp.getOperands().end())
        return false;
    return true;
  };
  if (c.initIf && (!covers(c.initIf) || !holdsOnlyAt(c.initIf, first)))
    return false;
  if (c.finalIf && (!covers(c.finalIf) || !holdsOnlyAt(c.finalIf, last)))
    return false;
  return true;
}

// Strip-mine r* into kk (0..ceil(X/P)) and p (0..P), p directly inside kk, so
// the iteration order is unchanged; uses of r* become kk*P + p, and the body is
// guarded by kk*P + p < X when P does not divide X. Returns
// {p IV, kk*P + p, kk*P}.
static std::tuple<Value, Value, Value> stripMine(Candidate &c) {
  auto r = c.rstar;
  OpBuilder sb(r);
  auto loc = r.getLoc();
  int64_t X = r.getConstantUpperBound();
  auto kk = sb.create<AffineForOp>(loc, 0, (X + c.P - 1) / c.P);
  sb.setInsertionPointToStart(kk.getBody());
  auto pl = sb.create<AffineForOp>(loc, 0, c.P);
  sb.setInsertionPointToStart(pl.getBody());
  auto d0 = sb.getAffineDimExpr(0), d1 = sb.getAffineDimExpr(1);
  auto full = sb.create<AffineApplyOp>(loc, AffineMap::get(2, 0, d0 * c.P + d1),
                                       ValueRange{kk.getInductionVar(), pl.getInductionVar()});
  auto base = sb.create<AffineApplyOp>(loc, AffineMap::get(1, 0, d0 * c.P),
                                       ValueRange{kk.getInductionVar()});
  // body destination: p's body, or a guard kk*P + p <= X-1 when P does not divide X
  Block *destBlock = pl.getBody();
  if (X % c.P) {
    auto guard = IntegerSet::get(2, 0, {getAffineConstantExpr(X - 1, sb.getContext()) - d0 * c.P - d1},
                                 {false});
    auto ifOp = sb.create<AffineIfOp>(loc, guard, ValueRange{kk.getInductionVar(), pl.getInductionVar()},
                                      /*withElseRegion=*/false);
    destBlock = ifOp.getThenBlock();
  }
  auto &dst = destBlock->getOperations();
  auto &src = r.getBody()->getOperations();
  dst.splice(std::prev(dst.end()), src, src.begin(), std::prev(src.end()));
  r.getInductionVar().replaceAllUsesWith(full.getResult());
  // the loop directive (pipelining) stays on the innermost of the new loops
  for (auto attr : r->getAttrs())
    if (!pl->hasAttr(attr.getName()))
      pl->setAttr(attr.getName(), attr.getValue());
  if (c.pipe == r)
    c.pipe = pl;
  r.erase();
  return {pl.getInductionVar(), full.getResult(), base.getResult()};
}

// memref<shape x P>: the original partitioning, and the partial index p as the
// innermost, unpartitioned dim, so that within a bank the address is
// offset * P + p and HLS sees the recurrence distance P (a bank per partial,
// i.e. partitioning p, hides it behind a mux: measured II = 6 instead of 1).
static MemRefType partialType(MemRefType mt, int64_t P, bool partitionP = false) {
  auto ctx = mt.getContext();
  unsigned rank = mt.getRank();
  SmallVector<int64_t> shape(mt.getShape().begin(), mt.getShape().end());
  shape.push_back(P);
  SmallVector<AffineExpr> res;
  if (!mt.getLayout().isIdentity()) {
    auto lay = mt.getLayout().getAffineMap();
    for (unsigned i = 0; i < rank; i++) res.push_back(lay.getResult(i));
    res.push_back(getAffineConstantExpr(0, ctx));
    for (unsigned i = rank; i < lay.getNumResults(); i++) res.push_back(lay.getResult(i));
  } else {
    for (unsigned i = 0; i <= rank; i++) res.push_back(getAffineConstantExpr(0, ctx));
    for (unsigned i = 0; i < rank; i++) res.push_back(getAffineDimExpr(i, ctx));
  }
  if (partitionP)  // partition index of the P dim: identity = complete partition
    res[rank] = getAffineDimExpr(rank, ctx);
  res.push_back(getAffineDimExpr(rank, ctx));
  return MemRefType::get(shape, mt.getElementType(), AffineMap::get(rank + 1, 0, res, ctx),
                         mt.getMemorySpace());
}

// Largest value of `e` when dim i ranges over [0, ub[i]) (ub[i] < 0: unknown),
// for sums of non-negative multiples of dims and constants; -1 otherwise.
static int64_t affineMax(AffineExpr e, ArrayRef<int64_t> ub) {
  if (auto d = e.dyn_cast<AffineDimExpr>())
    return ub[d.getPosition()] > 0 ? ub[d.getPosition()] - 1 : -1;
  if (auto c = e.dyn_cast<AffineConstantExpr>())
    return c.getValue() >= 0 ? c.getValue() : -1;
  if (auto b = e.dyn_cast<AffineBinaryOpExpr>()) {
    if (e.getKind() == AffineExprKind::Add) {
      auto l = affineMax(b.getLHS(), ub), r = affineMax(b.getRHS(), ub);
      return l < 0 || r < 0 ? -1 : l + r;
    }
    if (e.getKind() == AffineExprKind::Mul) {
      auto c = b.getRHS().dyn_cast<AffineConstantExpr>();
      auto l = affineMax(b.getLHS(), ub);
      return c && c.getValue() >= 0 && l >= 0 ? l * c.getValue() : -1;
    }
  }
  return -1;
}

// Sum `vals` as a balanced pairwise tree of addf (ceil(log2 n) levels).
static Value treeSum(OpBuilder &b, Location loc, SmallVector<Value> vals) {
  while (vals.size() > 1) {
    SmallVector<Value> next;
    for (unsigned i = 0; i + 1 < vals.size(); i += 2)
      next.push_back(b.create<arith::AddFOp>(loc, vals[i], vals[i + 1]));
    if (vals.size() % 2)
      next.push_back(vals.back());
    vals = next;
  }
  return vals.front();
}

// Replace the point loops of `c` by: the non-reduction point loops (original
// order), one copy of the product slice per reduction iteration (fully
// unrolled, innermost reduction loop varying fastest), a balanced tree over
// the products, one accumulator update (init on the first iteration), and the
// final block (with a P-way merge when P > 1).
static void rewrite(Candidate &c, bool depPragma) {
  Value pIV, rFull, rBase;
  if (c.P > 1)
    std::tie(pIV, rFull, rBase) = stripMine(c);
  OpBuilder b(c.points.front());
  auto loc = c.store.getLoc();
  Block *body = c.points.back().getBody();
  IRMapping map;
  // non-reduction point loops, in their original order
  for (auto l : c.keep) {
    auto nl = b.create<AffineForOp>(loc, l.getConstantLowerBound(), l.getConstantUpperBound());
    for (auto attr : l->getAttrs())
      if (!nl->hasAttr(attr.getName()))
        nl->setAttr(attr.getName(), attr.getValue());
    map.map(l.getInductionVar(), nl.getInductionVar());
    b.setInsertionPointToStart(nl.getBody());
  }
  // the product slice of the body (everything except the accumulation)
  SmallVector<Operation *> slice;
  for (auto &op : *body) {
    if (&op == c.store.getOperation() || &op == c.load.getOperation() ||
        &op == c.add.getOperation() || &op == c.initIf.getOperation() ||
        &op == c.finalIf.getOperation() || isa<AffineYieldOp>(op))
      continue;
    slice.push_back(&op);
  }
  // enumerate the reduction iterations
  SmallVector<Value> products;
  SmallVector<int64_t> cur;
  for (auto l : c.red)
    cur.push_back(l.getConstantLowerBound());
  while (true) {
    IRMapping m = map;
    for (unsigned i = 0; i < c.red.size(); i++)
      m.map(c.red[i].getInductionVar(),
            b.create<arith::ConstantIndexOp>(loc, cur[i]).getResult());
    for (auto op : slice)
      b.clone(*op, m);
    products.push_back(m.lookup(c.product));
    // odometer: the innermost reduction loop varies fastest, as in the original nest
    int d = (int)c.red.size() - 1;
    while (d >= 0) {
      if (++cur[d] < c.red[d].getConstantUpperBound())
        break;
      cur[d] = c.red[d].getConstantLowerBound();
      d--;
    }
    if (d < 0)
      break;
  }
  // balanced pairwise tree
  Value sum = treeSum(b, loc, products);
  // old accumulator value
  SmallVector<Value> idxOps;
  for (auto v : c.store.getMapOperands())
    idxOps.push_back(map.lookupOrDefault(v));
  Value M = c.store.getMemRef();
  // accumulator storage: M, or M2[p][idx] with P partial accumulators
  Value acc = M, fin;
  AffineMap accMap = c.store.getAffineMap();
  SmallVector<Value> accOps = idxOps;
  // storage of the partial accumulators: the outputs in flight only (outer
  // tile IVs dropped from the index), when every index stays a non-negative sum
  MemRefType accBase = M.getType().cast<MemRefType>();
  AffineMap storeMap = c.store.getAffineMap();
  if (c.P > 1 && c.contract && storeMap.getNumSymbols() == 0) {
    auto om = storeMap;
    auto opnds = c.store.getMapOperands();
    SmallVector<AffineExpr> rep;
    SmallVector<int64_t> ub;
    bool ok = true;
    for (unsigned i = 0; i < om.getNumDims(); i++) {
      Value v = opnds[i];
      bool isOuter = llvm::any_of(c.outer, [&](AffineForOp l) { return l.getInductionVar() == v; });
      rep.push_back(isOuter ? getAffineConstantExpr(0, om.getContext()) : getAffineDimExpr(i, om.getContext()));
      int64_t u = -1;
      if (auto l = getForInductionVarOwner(v))
        if (l.hasConstantBounds() && l.getConstantLowerBound() == 0 && l.getStep() == 1)
          u = l.getConstantUpperBound();
      ub.push_back(isOuter ? 1 : u);
    }
    auto nm = om.replaceDimsAndSymbols(rep, {}, om.getNumDims(), 0);
    SmallVector<int64_t> shape;
    for (auto e : nm.getResults()) {
      auto mx = affineMax(simplifyAffineExpr(e, nm.getNumDims(), 0), ub);
      if (mx < 0) ok = false;
      shape.push_back(mx + 1);
    }
    if (ok) {
      storeMap = AffineMap::get(nm.getNumDims(), 0, llvm::to_vector(llvm::map_range(nm.getResults(),
                                [&](AffineExpr e) { return simplifyAffineExpr(e, nm.getNumDims(), 0); })),
                                om.getContext());
      accBase = MemRefType::get(shape, accBase.getElementType(), accBase.getLayout(), accBase.getMemorySpace());
      LLVM_DEBUG(llvm::dbgs() << "partial accumulators contracted to the outputs in flight\n");
    }
  }
  if (c.P > 1) {
    auto alloc = M.getDefiningOp<memref::AllocOp>();
    OpBuilder ab(alloc);
    auto na = ab.create<memref::AllocOp>(alloc.getLoc(), partialType(accBase, c.P),
                                         alloc.getAlignmentAttr());
    acc = na.getResult();
    if (depPragma) {
      // `acc` is accessed only by the recurrence load/store pair. The p loop
      // sits outside the D loops below r*, so one partial is updated again
      // P * D pipeline iterations later: that is the true distance. The final
      // merge reads a shadow copy `fin` (written every iteration, P dim fully
      // partitioned, no pragma) so that HLS still orders it after the recent
      // updates (merging from `acc` under the pragma gave wrong RTL results).
      na->setAttr("hls.dep_distance", ab.getI64IntegerAttr(c.P * c.D));
      fin = ab.create<memref::AllocOp>(alloc.getLoc(), partialType(accBase, c.P, true),
                                       alloc.getAlignmentAttr()).getResult();
    }
    // access (idx..., p): p is a new last dim (dims come before symbols)
    auto om = storeMap;
    unsigned nd = om.getNumDims();
    SmallVector<AffineExpr> ar;
    for (auto e : om.getResults())
      ar.push_back(e.shiftSymbols(om.getNumSymbols(), 1, nd));
    ar.push_back(b.getAffineDimExpr(nd));
    accMap = AffineMap::get(nd + 1, om.getNumSymbols(), ar, b.getContext());
    accOps.assign(idxOps.begin(), idxOps.begin() + nd);
    accOps.push_back(pIV);
    accOps.append(idxOps.begin() + nd, idxOps.end());
  }
  Value old;
  if (c.initIf) {
    DenseMap<Value, int64_t> first;
    for (auto l : c.red)
      first[l.getInductionVar()] = l.getConstantLowerBound();
    // each partial accumulator starts at kk == 0 (r* = kk*P instead of kk*P + p)
    DenseMap<Value, Value> repl;
    if (c.P > 1)
      repl[rFull] = rBase;
    SmallVector<Value> setOps;
    auto set = substituteSet(c.initIf, first, map, setOps, repl);
    auto ifOp = b.create<AffineIfOp>(loc, TypeRange{c.add.getType()}, set, setOps,
                                     /*withElseRegion=*/true);
    OpBuilder tb = ifOp.getThenBodyBuilder();
    tb.create<AffineYieldOp>(loc, c.initValue);
    OpBuilder eb = ifOp.getElseBodyBuilder();
    auto ld = eb.create<AffineLoadOp>(loc, acc, accMap, accOps);
    eb.create<AffineYieldOp>(loc, ld.getResult());
    old = ifOp.getResult(0);
  } else {
    old = b.create<AffineLoadOp>(loc, acc, accMap, accOps);
  }
  auto upd = b.create<arith::AddFOp>(loc, old, sum);
  b.create<AffineStoreOp>(loc, upd, acc, accMap, accOps);
  if (fin)
    b.create<AffineStoreOp>(loc, upd, fin, accMap, accOps);
  if (c.finalIf) {
    DenseMap<Value, int64_t> last;
    for (auto l : c.red)
      last[l.getInductionVar()] = l.getConstantUpperBound() - 1;
    SmallVector<Value> setOps;
    auto set = substituteSet(c.finalIf, last, map, setOps);
    auto ifOp = b.create<AffineIfOp>(loc, TypeRange{}, set, setOps, /*withElseRegion=*/false);
    OpBuilder tb = ifOp.getThenBodyBuilder();
    IRMapping m = map;
    // R IVs inside the final block take their last values
    for (auto l : c.red)
      m.map(l.getInductionVar(),
            tb.create<arith::ConstantIndexOp>(loc, l.getConstantUpperBound() - 1).getResult());
    // with partial accumulators, the final value is the merge of the P partials
    // (the current one is p = P-1 at the last iteration)
    Value merged;
    if (c.P > 1) {
      SmallVector<Value> parts;
      // the last update is partial (X-1) mod P; the others are already final
      int64_t X = c.rstarTrip, plast = (X - 1) % c.P;
      for (int64_t j = 0; j < c.P; j++) {
        if (j == plast)
          continue;
        unsigned nd = c.store.getAffineMap().getNumDims();
        SmallVector<Value> ops(idxOps.begin(), idxOps.begin() + nd);
        ops.push_back(tb.create<arith::ConstantIndexOp>(loc, j).getResult());
        ops.append(idxOps.begin() + nd, idxOps.end());
        parts.push_back(tb.create<AffineLoadOp>(loc, fin ? fin : acc, accMap, ops));
      }
      parts.push_back(upd);
      merged = treeSum(tb, loc, parts);
    }
    for (auto &op : c.finalIf.getThenBlock()->without_terminator()) {
      auto ld = dyn_cast<AffineLoadOp>(op);
      if (merged && ld && ld.getMemRef() == M) {
        m.map(ld.getResult(), merged);
        continue;
      }
      tb.clone(op, m);
    }
  }
  c.points.front()->erase();
  if (c.P > 1)
    if (auto alloc = M.getDefiningOp<memref::AllocOp>())
      if (alloc->use_empty())
        alloc->erase();
}

// Pass driver: every loop with a pipeline directive in the function is a
// candidate; accepted ones are rewritten, then the constant IVs are folded
// into the affine maps of the new ops.
struct TreeFirstReduction : public TreeFirstReductionBase<TreeFirstReduction> {
  void runOnOperation() override {
    auto func = getOperation();
    SmallVector<AffineForOp> pipes;
    func.walk([&](AffineForOp loop) {
      auto dir = getLoopDirective(loop);
      if (dir && dir.getPipeline())
        pipes.push_back(loop);
    });
    unsigned n = 0;
    for (auto pipe : pipes) {
      Candidate c;
      if (!analyze(pipe, c, partialLatency, maxPartials, partialThreshold)) {
        if (auto a = pipe->getAttrOfType<IntegerAttr>("hls.partials"))
          llvm::errs() << "tree-first: warning: " << func.getName() << " left as is although the optimizer chose P="
                       << a.getInt() << "\n";
        LLVM_DEBUG(llvm::dbgs() << func.getName() << ": loop left as is\n");
        continue;
      }
      if (c.P > 1)
        llvm::errs() << "tree-first: " << func.getName() << " partial accumulators P=" << c.P << "\n";
      rewrite(c, depPragma);
      n++;
    }
    if (n == 0)
      return;
    func->setAttr("hls.expression_balance_off", UnitAttr::get(func.getContext()));
    // fold the constant IVs into the affine maps / sets of the new ops
    RewritePatternSet patterns(func.getContext());
    AffineLoadOp::getCanonicalizationPatterns(patterns, func.getContext());
    AffineStoreOp::getCanonicalizationPatterns(patterns, func.getContext());
    AffineIfOp::getCanonicalizationPatterns(patterns, func.getContext());
    AffineApplyOp::getCanonicalizationPatterns(patterns, func.getContext());
    (void)applyPatternsAndFoldGreedily(func, std::move(patterns));
    llvm::errs() << "tree-first: " << func.getName() << " rewrote " << n << " loop(s)\n";
  }
};

} // namespace

std::unique_ptr<Pass> streamhls::createTreeFirstReductionPass() {
  return std::make_unique<TreeFirstReduction>();
}
