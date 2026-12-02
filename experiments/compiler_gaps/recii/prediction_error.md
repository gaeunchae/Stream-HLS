# Prediction error: original model vs RecMII (artifact designs, RTL cycles from Vitis 2023.2)

designs with RTL cycles: 91; scored by the RecMII model on the identical design: 67

- **all** original: n=67  geo-mean |err| 1.275x  max 4.02x  within 10%: 53/67
- **all** RecMII:   n=67  geo-mean |err| 1.049x  max 2.63x  within 10%: 61/67
- **excl. opt2** original: n=59  geo-mean |err| 1.317x  max 4.02x  within 10%: 45/59
- **excl. opt2** RecMII:   n=59  geo-mean |err| 1.055x  max 2.63x  within 10%: 53/59

## By optimization level

| opt | n | original geo-mean / max | RecMII geo-mean / max |
|---|---|---|---|
| opt1 | 13 | 1.020x / 1.25x | 1.020x / 1.25x |
| opt2 | 8 | 1.003x / 1.02x | 1.003x / 1.02x |
| opt3 | 10 | 3.484x / 4.02x | 1.091x / 1.24x |
| opt4 | 9 | 1.253x / 2.96x | 1.034x / 1.08x |
| opt5 | 27 | 1.055x / 2.16x | 1.066x / 2.63x |

## Per design (RTL / predicted)

| design | RTL | orig pred | RTL/orig | RecMII pred | RTL/RecMII | tree-first pred |
|---|---|---|---|---|---|---|
| cnns/opt1/DepthwiseSeparableConvBlock | 6,626,899 | 6,526,491 | 1.02 | 6,526,491 | 1.02 | 6,526,491 |
| cnns/opt1/ResidualBlock | 57,906,819 | 57,856,567 | 1.00 | 57,856,567 | 1.00 | 57,856,567 |
| cnns/opt2/DepthwiseSeparableConvBlock | 1,039,800 |  |  |  |  |  |
| cnns/opt2/ResidualBlock | 7,949,981 |  |  |  |  |  |
| cnns/opt3/DepthwiseSeparableConvBlock | 331,610 | 281,355 | 1.18 |  |  |  |
| cnns/opt3/ResidualBlock | 7,251,431 | 4,142,220 | 1.75 |  |  |  |
| cnns/opt4/DepthwiseSeparableConvBlock | 134,538 | 84,245 | 1.60 |  |  |  |
| cnns/opt4/ResidualBlock | 2,090,519 | 1,045,640 | 2.00 |  |  |  |
| cnns/opt5/DepthwiseSeparableConvBlock | 134,541 | 84,245 | 1.60 |  |  |  |
| cnns/opt5/ResidualBlock | 2,092,531 | 1,045,640 | 2.00 |  |  |  |
| mlps/opt1/Autoencoder | 29,754,387 | 26,817,276 | 1.11 |  |  |  |
| mlps/opt1/ResMLP | 18,355,421 | 18,359,291 | 1.00 |  |  |  |
| mlps/opt2/Autoencoder | 7,440,860 | 6,656,880 | 1.12 |  |  |  |
| mlps/opt2/ResMLP | 4,598,945 | 4,199,170 | 1.10 |  |  |  |
| mlps/opt3/Autoencoder | 1,194,585 | 144,936 | 8.24 |  |  |  |
| mlps/opt3/ResMLP | 675,122 | 135,608 | 4.98 |  |  |  |
| mlps/opt4/Autoencoder | 506,027 | 53,167 | 9.52 |  |  |  |
| mlps/opt4/ResMLP | 382,566 | 33,125 | 11.55 |  |  |  |
| mlps/opt5/Autoencoder | 39,178 | 36,234 | 1.08 |  |  |  |
| mlps/opt5/ResMLP | 39,782 | 33,125 | 1.20 |  |  |  |
| polybench/streamhls/220_DSPs/opt5/atax | 15,855 | 15,794 | 1.00 | 15,794 | 1.00 | 15,794 |
| polybench/streamhls/220_DSPs/opt5/bicg | 8,033 | 7,994 | 1.00 | 7,994 | 1.00 | 7,994 |
| polybench/streamhls/220_DSPs/opt5/gemm | 330,053 | 329,999 | 1.00 | 329,999 | 1.00 | 329,999 |
| polybench/streamhls/220_DSPs/opt5/gesummv | 3,177 | 3,124 | 1.02 | 3,124 | 1.02 | 3,124 |
| polybench/streamhls/220_DSPs/opt5/k2mm | 378,254 | 378,175 | 1.00 | 378,175 | 1.00 | 378,175 |
| polybench/streamhls/220_DSPs/opt5/k3mm | 601,511 | 601,469 | 1.00 | 601,469 | 1.00 | 601,469 |
| polybench/streamhls/220_DSPs/opt5/mvt | 8,041 | 7,999 | 1.01 | 7,999 | 1.01 | 7,999 |
| polybench/streamhls/2560_DSPs/opt1/atax | 1,277,665 | 1,277,636 | 1.00 | 1,277,636 | 1.00 | 1,277,636 |
| polybench/streamhls/2560_DSPs/opt1/bicg | 639,612 | 639,596 | 1.00 | 639,596 | 1.00 | 639,596 |
| polybench/streamhls/2560_DSPs/opt1/gemm | 42,240,027 | 42,239,996 | 1.00 | 42,239,996 | 1.00 | 42,239,996 |
| polybench/streamhls/2560_DSPs/opt1/gesummv | 250,024 | 249,996 | 1.00 | 249,996 | 1.00 | 249,996 |
| polybench/streamhls/2560_DSPs/opt1/k2mm | 30,254,881 | 30,096,832 | 1.01 | 30,096,832 | 1.01 | 30,096,832 |
| polybench/streamhls/2560_DSPs/opt1/k3mm | 63,840,026 | 63,839,992 | 1.00 | 63,839,992 | 1.00 | 63,839,992 |
| polybench/streamhls/2560_DSPs/opt1/mvt | 800,016 | 639,996 | 1.25 | 639,996 | 1.25 | 639,996 |
| polybench/streamhls/2560_DSPs/opt2/atax | 319,441 | 319,409 | 1.00 | 319,409 | 1.00 | 319,409 |
| polybench/streamhls/2560_DSPs/opt2/bicg | 159,917 | 159,899 | 1.00 | 159,899 | 1.00 | 159,899 |
| polybench/streamhls/2560_DSPs/opt2/gemm | 10,560,032 | 10,560,000 | 1.00 | 10,559,999 | 1.00 | 10,559,999 |
| polybench/streamhls/2560_DSPs/opt2/gesummv | 62,531 | 62,499 | 1.00 | 62,499 | 1.00 | 62,499 |
| polybench/streamhls/2560_DSPs/opt2/k2mm | 7,561,670 | 7,561,620 | 1.00 |  |  |  |
| polybench/streamhls/2560_DSPs/opt2/k3mm | 8,815,622 | 8,778,180 | 1.00 |  |  |  |
| polybench/streamhls/2560_DSPs/opt2/mvt | 160,020 | 159,999 | 1.00 | 159,999 | 1.00 | 159,999 |
| polybench/streamhls/2560_DSPs/opt3/atax | 33,763 | 8,420 | 4.01 | 33,680 | 1.00 | 8,420 |
| polybench/streamhls/2560_DSPs/opt3/bicg | 17,091 | 4,260 | 4.01 | 17,040 | 1.00 | 4,260 |
| polybench/streamhls/2560_DSPs/opt3/gemm | 384,038 | 95,996 | 4.00 | 383,984 | 1.00 | 95,996 |
| polybench/streamhls/2560_DSPs/opt3/gesummv | 10,038 | 2,496 | 4.02 | 9,984 | 1.01 | 2,496 |
| polybench/streamhls/2560_DSPs/opt3/k2mm | 580,417 | 145,080 | 4.00 | 580,320 | 1.00 | 145,080 |
| polybench/streamhls/2560_DSPs/opt3/k3mm | 1,276,852 | 319,192 | 4.00 |  |  |  |
| polybench/streamhls/2560_DSPs/opt3/mvt | 10,656 | 3,120 | 3.42 | 13,104 | 0.81 | 3,120 |
| polybench/streamhls/2560_DSPs/opt4/atax | 2,180 | 2,105 | 1.04 | 2,105 | 1.04 | 2,105 |
| polybench/streamhls/2560_DSPs/opt4/bicg | 1,112 | 1,065 | 1.04 | 1,065 | 1.04 | 1,065 |
| polybench/streamhls/2560_DSPs/opt4/gemm | 24,051 | 23,999 | 1.00 | 23,999 | 1.00 | 23,999 |
| polybench/streamhls/2560_DSPs/opt4/gesummv | 673 | 624 | 1.08 | 624 | 1.08 | 624 |
| polybench/streamhls/2560_DSPs/opt4/k2mm | 36,857 | 36,764 | 1.00 |  |  |  |
| polybench/streamhls/2560_DSPs/opt4/k3mm | 49,092 | 49,019 | 1.00 | 49,019 | 1.00 | 49,019 |
| polybench/streamhls/2560_DSPs/opt4/mvt | 667 | 624 | 1.07 | 624 | 1.07 | 624 |
| polybench/streamhls/2560_DSPs/opt5/atax | 2,180 | 2,105 | 1.04 | 2,105 | 1.04 | 2,105 |
| polybench/streamhls/2560_DSPs/opt5/bicg | 1,112 | 1,065 | 1.04 | 1,065 | 1.04 | 1,065 |
| polybench/streamhls/2560_DSPs/opt5/gemm | 24,051 | 23,999 | 1.00 | 23,999 | 1.00 | 23,999 |
| polybench/streamhls/2560_DSPs/opt5/gesummv | 673 | 624 | 1.08 | 624 | 1.08 | 624 |
| polybench/streamhls/2560_DSPs/opt5/k2mm | 36,352 | 35,928 | 1.01 | 35,928 | 1.01 | 35,928 |
| polybench/streamhls/2560_DSPs/opt5/k3mm | 49,092 | 49,019 | 1.00 | 49,019 | 1.00 | 49,019 |
| polybench/streamhls/2560_DSPs/opt5/mvt | 667 | 624 | 1.07 | 624 | 1.07 | 624 |
| polybench/streamhls/9024_DSPs/opt5/atax | 2,180 | 2,105 | 1.04 | 2,105 | 1.04 | 2,105 |
| polybench/streamhls/9024_DSPs/opt5/bicg | 1,112 | 1,065 | 1.04 | 1,065 | 1.04 | 1,065 |
| polybench/streamhls/9024_DSPs/opt5/gemm | 7,100 | 7,039 | 1.01 | 7,039 | 1.01 | 7,039 |
| polybench/streamhls/9024_DSPs/opt5/gesummv | 673 | 624 | 1.08 | 624 | 1.08 | 624 |
| polybench/streamhls/9024_DSPs/opt5/k2mm | 11,832 | 11,418 | 1.04 | 11,418 | 1.04 | 11,418 |
| polybench/streamhls/9024_DSPs/opt5/k3mm | 14,357 | 13,894 | 1.03 | 13,894 | 1.03 | 13,894 |
| polybench/streamhls/9024_DSPs/opt5/mvt | 550 | 255 | 2.16 | 510 | 1.08 | 255 |
| synthetic/opt1/k7mmseq_balanced | 1,145,445 | 1,145,340 | 1.00 | 1,145,340 | 1.00 | 1,145,340 |
| synthetic/opt1/k7mmseq_unbalanced | 4,292,833 | 4,237,040 | 1.01 | 4,237,040 | 1.01 | 4,237,040 |
| synthetic/opt2/k7mmseq_balanced | 286,437 | 286,335 | 1.00 | 286,335 | 1.00 | 286,335 |
| synthetic/opt2/k7mmseq_unbalanced | 1,083,518 | 1,057,120 | 1.02 | 1,057,124 | 1.02 | 1,057,124 |
| synthetic/opt3/k7mmseq_balanced | 66,573 | 22,140 | 3.01 | 66,420 | 1.00 | 22,140 |
| synthetic/opt3/k7mmseq_unbalanced | 114,661 | 36,784 | 3.12 | 142,096 | 0.81 | 36,784 |
| synthetic/opt4/k7mmseq_balanced | 5,684 | 5,535 | 1.03 | 5,535 | 1.03 | 5,535 |
| synthetic/opt4/k7mmseq_unbalanced | 51,616 | 17,431 | 2.96 | 49,351 | 1.05 | 17,431 |
| synthetic/opt5/k7mmseq_balanced | 5,684 | 5,535 | 1.03 | 5,535 | 1.03 | 5,535 |
| synthetic/opt5/k7mmseq_unbalanced | 10,036 | 9,196 | 1.09 | 9,196 | 1.09 | 9,196 |
| synthetic/opt5/k7mmtree_balanced | 8,262 | 8,175 | 1.01 | 8,175 | 1.01 | 8,175 |
| synthetic/opt5/k7mmtree_unbalanced | 8,750 | 8,221 | 1.06 | 8,221 | 1.06 | 8,221 |
| transformers/opt1/FeedForward | 67,276,842 | 67,271,675 | 1.00 | 67,271,675 | 1.00 | 67,271,675 |
| transformers/opt1/MultiHeadSelfAttention1 | 10,531,237 | 10,579,822 | 1.00 | 10,579,822 | 1.00 | 10,579,822 |
| transformers/opt2/FeedForward | 16,811,056 | 16,809,700 | 1.00 | 16,809,727 | 1.00 | 16,809,727 |
| transformers/opt2/MultiHeadSelfAttention1 | 2,693,533 | 2,687,110 | 1.00 |  |  |  |
| transformers/opt3/FeedForward | 1,053,645 | 263,355 | 4.00 | 1,311,195 | 0.80 | 263,355 |
| transformers/opt3/MultiHeadSelfAttention1 | 267,720 | 134,830 | 1.99 | 332,318 | 0.81 | 134,830 |
| transformers/opt4/FeedForward | 131,467 | 65,775 | 2.00 | 131,310 | 1.00 | 65,775 |
| transformers/opt4/MultiHeadSelfAttention1 | 39,469 | 35,298 | 1.12 |  |  |  |
| transformers/opt5/FeedForward | 65,997 | 65,775 | 1.00 | 65,775 | 1.00 | 65,775 |
| transformers/opt5/MultiHeadSelfAttention1 | 35,143 | 35,135 | 1.00 | 92,472 | 0.38 | 59,708 |

not scored (24): cnns/opt2/DepthwiseSeparableConvBlock, cnns/opt2/ResidualBlock, cnns/opt3/DepthwiseSeparableConvBlock, cnns/opt3/ResidualBlock, cnns/opt4/DepthwiseSeparableConvBlock, cnns/opt4/ResidualBlock, cnns/opt5/DepthwiseSeparableConvBlock, cnns/opt5/ResidualBlock, mlps/opt1/Autoencoder, mlps/opt1/ResMLP, mlps/opt2/Autoencoder, mlps/opt2/ResMLP, mlps/opt3/Autoencoder, mlps/opt3/ResMLP, mlps/opt4/Autoencoder, mlps/opt4/ResMLP, mlps/opt5/Autoencoder, mlps/opt5/ResMLP, polybench/streamhls/2560_DSPs/opt2/k2mm, polybench/streamhls/2560_DSPs/opt2/k3mm, polybench/streamhls/2560_DSPs/opt3/k3mm, polybench/streamhls/2560_DSPs/opt4/k2mm, transformers/opt2/MultiHeadSelfAttention1, transformers/opt4/MultiHeadSelfAttention1

## Designs the RecMII model chooses itself (mode 1, free) vs the artifact design

Both columns are RecMII-model predictions, so the ratio is the predicted gain under the new model.

| design | artifact design (RecMII pred) | RecMII-chosen (pred) | DSP chosen | same design? |
|---|---|---|---|---|
| cnns/opt1/DepthwiseSeparableConvBlock | 6,526,491 | 6,526,491 |  | same |
| cnns/opt1/ResidualBlock | 57,856,567 | 57,856,567 |  | same |
| cnns/opt3/DepthwiseSeparableConvBlock |  | 281,355 | 56 | diff |
| cnns/opt3/ResidualBlock |  | 8,270,975 | 64 | diff |
| cnns/opt4/DepthwiseSeparableConvBlock |  | 84,245 | 56 | diff |
| cnns/opt4/ResidualBlock |  | 1,045,645 | 64 | diff |
| cnns/opt5/DepthwiseSeparableConvBlock |  | 84,245 | 56 | diff |
| cnns/opt5/ResidualBlock |  | 1,045,645 | 64 | diff |
| mlps/opt1/Autoencoder |  | 26,817,276 |  | diff |
| mlps/opt1/ResMLP |  | 18,359,291 |  | diff |
| mlps/opt2/Autoencoder |  | 6,656,883 |  | diff |
| mlps/opt2/ResMLP |  | 4,199,252 |  | diff |
| mlps/opt3/Autoencoder |  | 553,916 | 480 | diff |
| mlps/opt3/ResMLP |  | 543,256 | 464 | diff |
| mlps/opt4/Autoencoder |  | 108,763 | 480 | diff |
| mlps/opt4/ResMLP |  | 33,213 | 452 | diff |
| mlps/opt5/Autoencoder |  | 50,294 | 512 | diff |
| mlps/opt5/ResMLP |  | 33,134 | 452 | diff |
| polybench/streamhls/220_DSPs/opt5/atax | 15,794 | 15,794 | 200 | same |
| polybench/streamhls/220_DSPs/opt5/bicg | 7,994 | 7,994 | 200 | diff |
| polybench/streamhls/220_DSPs/opt5/gemm | 329,999 | 329,999 | 192 | diff |
| polybench/streamhls/220_DSPs/opt5/gesummv | 3,124 | 3,124 | 216 | same |
| polybench/streamhls/220_DSPs/opt5/k2mm | 378,175 | 378,175 | 216 | same |
| polybench/streamhls/220_DSPs/opt5/k3mm | 601,469 | 601,468 | 220 | diff |
| polybench/streamhls/220_DSPs/opt5/mvt | 7,999 | 7,999 | 200 | diff |
| polybench/streamhls/2560_DSPs/opt1/atax | 1,277,636 | 1,277,636 |  | same |
| polybench/streamhls/2560_DSPs/opt1/bicg | 639,596 | 639,596 |  | same |
| polybench/streamhls/2560_DSPs/opt1/gemm | 42,239,996 | 42,239,996 |  | same |
| polybench/streamhls/2560_DSPs/opt1/gesummv | 249,996 | 249,996 |  | same |
| polybench/streamhls/2560_DSPs/opt1/k2mm | 30,096,832 | 30,096,832 |  | same |
| polybench/streamhls/2560_DSPs/opt1/k3mm | 63,839,992 | 63,839,992 |  | same |
| polybench/streamhls/2560_DSPs/opt1/mvt | 639,996 | 639,996 |  | same |
| polybench/streamhls/2560_DSPs/opt2/atax | 319,409 | 319,409 |  | same |
| polybench/streamhls/2560_DSPs/opt2/bicg | 159,899 | 159,899 |  | same |
| polybench/streamhls/2560_DSPs/opt2/gemm | 10,559,999 | 10,559,999 |  | same |
| polybench/streamhls/2560_DSPs/opt2/gesummv | 62,499 | 62,499 |  | same |
| polybench/streamhls/2560_DSPs/opt2/k2mm |  | 7,561,619 |  | diff |
| polybench/streamhls/2560_DSPs/opt2/k3mm |  | 8,778,178 |  | diff |
| polybench/streamhls/2560_DSPs/opt2/mvt | 159,999 | 159,999 |  | same |
| polybench/streamhls/2560_DSPs/opt3/atax | 33,680 | 33,680 | 300 | same |
| polybench/streamhls/2560_DSPs/opt3/bicg | 17,040 | 17,040 | 300 | same |
| polybench/streamhls/2560_DSPs/opt3/gemm | 383,984 | 255,992 | 2530 | diff |
| polybench/streamhls/2560_DSPs/opt3/gesummv | 9,984 | 9,984 | 200 | same |
| polybench/streamhls/2560_DSPs/opt3/k2mm | 580,320 | 335,612 | 2538 | diff |
| polybench/streamhls/2560_DSPs/opt3/k3mm |  | 829,900 | 470 | diff |
| polybench/streamhls/2560_DSPs/opt3/mvt | 13,104 | 10,863 | 500 | diff |
| polybench/streamhls/2560_DSPs/opt4/atax | 2,105 | 2,105 | 300 | same |
| polybench/streamhls/2560_DSPs/opt4/bicg | 1,065 | 1,065 | 300 | same |
| polybench/streamhls/2560_DSPs/opt4/gemm | 23,999 | 23,999 | 2552 | same |
| polybench/streamhls/2560_DSPs/opt4/gesummv | 624 | 624 | 200 | same |
| polybench/streamhls/2560_DSPs/opt4/k2mm |  | 35,928 | 2452 | diff |
| polybench/streamhls/2560_DSPs/opt4/k3mm | 49,019 | 49,019 | 500 | same |
| polybench/streamhls/2560_DSPs/opt4/mvt | 624 | 624 | 512 | same |
| polybench/streamhls/2560_DSPs/opt5/atax | 2,105 | 2,105 | 300 | same |
| polybench/streamhls/2560_DSPs/opt5/bicg | 1,065 | 1,065 | 300 | same |
| polybench/streamhls/2560_DSPs/opt5/gemm | 23,999 | 23,999 | 2552 | diff |
| polybench/streamhls/2560_DSPs/opt5/gesummv | 624 | 624 | 200 | same |
| polybench/streamhls/2560_DSPs/opt5/k2mm | 35,928 | 35,928 | 2452 | diff |
| polybench/streamhls/2560_DSPs/opt5/k3mm | 49,019 | 49,019 | 500 | diff |
| polybench/streamhls/2560_DSPs/opt5/mvt | 624 | 624 | 512 | same |
| polybench/streamhls/9024_DSPs/opt5/atax | 2,105 | 2,105 | 1500 | same |
| polybench/streamhls/9024_DSPs/opt5/bicg | 1,065 | 1,065 | 1500 | same |
| polybench/streamhls/9024_DSPs/opt5/gemm | 7,039 | 7,039 | 8300 | diff |
| polybench/streamhls/9024_DSPs/opt5/gesummv | 624 | 624 | 1080 | same |
| polybench/streamhls/9024_DSPs/opt5/k2mm | 11,418 | 11,418 | 8892 | diff |
| polybench/streamhls/9024_DSPs/opt5/k3mm | 13,894 | 13,894 | 8800 | same |
| polybench/streamhls/9024_DSPs/opt5/mvt | 510 | 319 | 5000 | diff |
| synthetic/opt1/k7mmseq_balanced | 1,145,340 | 1,145,340 |  | same |
| synthetic/opt1/k7mmseq_unbalanced | 4,237,040 | 4,237,040 |  | same |
| synthetic/opt2/k7mmseq_balanced | 286,335 | 286,335 |  | same |
| synthetic/opt2/k7mmseq_unbalanced | 1,057,124 | 1,057,124 |  | same |
| synthetic/opt3/k7mmseq_balanced | 66,420 | 66,420 | 448 | same |
| synthetic/opt3/k7mmseq_unbalanced | 142,096 | 112,992 | 456 | diff |
| synthetic/opt4/k7mmseq_balanced | 5,535 | 5,535 | 448 | same |
| synthetic/opt4/k7mmseq_unbalanced | 49,351 | 49,351 | 456 | same |
| synthetic/opt5/k7mmseq_balanced | 5,535 | 5,535 | 448 | same |
| synthetic/opt5/k7mmseq_unbalanced | 9,196 | 9,196 | 456 | same |
| synthetic/opt5/k7mmtree_balanced | 8,175 | 8,175 | 448 | same |
| synthetic/opt5/k7mmtree_unbalanced | 8,221 | 12,030 | 488 | diff |
| transformers/opt1/FeedForward | 67,271,675 | 67,271,675 |  | same |
| transformers/opt1/MultiHeadSelfAttention1 | 10,579,822 | 10,579,822 |  | same |
| transformers/opt2/FeedForward | 16,809,727 | 16,809,727 |  | same |
| transformers/opt2/MultiHeadSelfAttention1 |  | 2,687,112 |  | diff |
| transformers/opt3/FeedForward | 1,311,195 | 791,019 | 512 | diff |
| transformers/opt3/MultiHeadSelfAttention1 | 332,318 | 332,318 | 512 | same |
| transformers/opt4/FeedForward | 131,310 | 66,015 | 512 | diff |
| transformers/opt4/MultiHeadSelfAttention1 |  | 36,089 | 512 | diff |
| transformers/opt5/FeedForward | 65,775 | 65,775 | 512 | diff |
| transformers/opt5/MultiHeadSelfAttention1 | 92,472 | 42,172 | 512 | diff |
