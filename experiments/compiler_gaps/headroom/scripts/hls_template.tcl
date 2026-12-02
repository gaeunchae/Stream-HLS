# Headroom experiment HLS driver (derived from the artifact hls.tcl).
# Differences vs the artifact: part xcu280 -> xcu55c (xcu280 not installed),
# kernel name / mode come from env vars instead of argv. Everything else
# (clock 3.33 ns, -unsafe_math_optimizations, vivado flow) is identical.
set k    $::env(HR_KERNEL)
set mode $::env(HR_MODE)
open_project hls_$k
set_top forward
add_files src/$k.cpp
add_files -tb src/${k}_tb.cpp
open_solution "solution1" -flow_target vivado
set_part {xcu55c-fsvh2892-2L-e}
create_clock -name ap_clk -period 3.33
config_compile -unsafe_math_optimizations
if {$mode == "csim"} {
  csim_design
} elseif {$mode == "syn"} {
  csynth_design
} elseif {$mode == "cosim"} {
  cosim_design
} elseif {$mode == "pnr"} {
  export_design -flow impl
  puts "HR_CLOCK_PERIOD [get_clock_period -name ap_clk -ns]"
} else {
  puts "Error: $mode is not a valid mode"
}
exit
