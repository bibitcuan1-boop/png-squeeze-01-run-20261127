# png-squeeze — squeeze screenshots into the smallest PNG

A lossless PNG encoder for 1280×720 RGBA screenshots. For each image it
analyses the pixels (opaque? grey? at most 256 colours? one fully
transparent key?), builds every exact form the image can take — palette by
count, palette by luminance, grey / grey+alpha / RGB / RGBA, with a tRNS
key where that holds the alpha — screens each form under fixed, minimum-sum,
fewest-pairs and brute-force per-row filter choices with zlib level 6, and
writes the winner with zlib level 9 under the best of the default and
filtered strategies. Deterministic: fixed work, no clock, no randomness.

Run: `node main.ts` reads `/input/<id>/image.png` and writes
`/output/<id>/image.png` for every instance of the set.

make.fun competition: png-squeeze-01-run-20261127
