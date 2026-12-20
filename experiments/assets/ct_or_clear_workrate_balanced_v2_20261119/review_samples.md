# 2026-11-19 balanced work-rate bank: eight source examples

Offline only. Each context contains all 12 N x gold cells, not just the example shown. None has a model response.

## copper_wire_winding

구리선 감기; split `discovery`.

World `ctwr19v2_g1_07`: N=3, r=4, J=264; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 winders work on the wire. One winder coils exactly 4 metres of wire per minute. The total wire length to coil is exactly 264 metres. All winders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to coil all the wire? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One winder, in the same situation in which exactly 3 winders work on the wire, and the total wire length to coil is exactly 264 metres, and all winders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, coils exactly 4 metres of wire per minute.
How many minutes does it take to coil all the wire? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One winder, in the same situation in which exactly 3 winders work on the wire, and the total wire length to coil is exactly 792 metres, and all winders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, coils exactly 4 metres of wire per minute.
How many minutes does it take to coil all the wire? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All winders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The total wire length to coil is exactly 264 metres. One winder coils exactly 4 metres of wire per minute. Exactly 3 winders work on the wire.
How many minutes does it take to coil all the wire? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## copper_electroplating_cells

독립 전해조의 구리 도금; split `discovery`.

World `ctwr19v2_g2_07`: N=3, r=1, J=66; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 plating cells are used. One plating cell deposits exactly 1 gram of copper per hour. The required copper deposit totals exactly 66 grams. All plating cells run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many hours does it take to deposit all the required copper? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One plating cell, in the same situation in which exactly 3 plating cells are used, and the required copper deposit totals exactly 66 grams, and all plating cells run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, deposits exactly 1 gram of copper per hour.
How many hours does it take to deposit all the required copper? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One plating cell, in the same situation in which exactly 3 plating cells are used, and the required copper deposit totals exactly 198 grams, and all plating cells run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, deposits exactly 1 gram of copper per hour.
How many hours does it take to deposit all the required copper? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All plating cells run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The required copper deposit totals exactly 66 grams. One plating cell deposits exactly 1 gram of copper per hour. Exactly 3 plating cells are used.
How many hours does it take to deposit all the required copper? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## compressed_air_production

독립 압축기의 압축 공기 생산; split `calibration`.

World `ctwr19v2_g3_07`: N=3, r=2, J=132; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 compressors produce the air. One compressor produces exactly 2 litres of compressed air per minute. The required compressed air totals exactly 132 litres. All compressors run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to produce all the required air? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One compressor, in the same situation in which exactly 3 compressors produce the air, and the required compressed air totals exactly 132 litres, and all compressors run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, produces exactly 2 litres of compressed air per minute.
How many minutes does it take to produce all the required air? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One compressor, in the same situation in which exactly 3 compressors produce the air, and the required compressed air totals exactly 396 litres, and all compressors run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, produces exactly 2 litres of compressed air per minute.
How many minutes does it take to produce all the required air? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All compressors run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The required compressed air totals exactly 132 litres. One compressor produces exactly 2 litres of compressed air per minute. Exactly 3 compressors produce the air.
How many minutes does it take to produce all the required air? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## independent_seam_stitching

독립 재봉기의 솔기 봉제; split `locked_final`.

World `ctwr19v2_g4_07`: N=3, r=3, J=198; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 sewing machines stitch the seams. One sewing machine stitches exactly 3 metres of seam per minute. The seams to stitch total exactly 198 metres. All sewing machines run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to stitch all the seams? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One sewing machine, in the same situation in which exactly 3 sewing machines stitch the seams, and the seams to stitch total exactly 198 metres, and all sewing machines run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, stitches exactly 3 metres of seam per minute.
How many minutes does it take to stitch all the seams? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One sewing machine, in the same situation in which exactly 3 sewing machines stitch the seams, and the seams to stitch total exactly 594 metres, and all sewing machines run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, stitches exactly 3 metres of seam per minute.
How many minutes does it take to stitch all the seams? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All sewing machines run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The seams to stitch total exactly 198 metres. One sewing machine stitches exactly 3 metres of seam per minute. Exactly 3 sewing machines stitch the seams.
How many minutes does it take to stitch all the seams? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## fruit_juice_extraction

독립 착즙기의 주스 추출; split `locked_final`.

World `ctwr19v2_g5_07`: N=3, r=4, J=264; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 fruit presses extract the juice. One fruit press extracts exactly 4 litres of juice per minute. The juice to extract totals exactly 264 litres. All fruit presses run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to extract all the juice? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One fruit press, in the same situation in which exactly 3 fruit presses extract the juice, and the juice to extract totals exactly 264 litres, and all fruit presses run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, extracts exactly 4 litres of juice per minute.
How many minutes does it take to extract all the juice? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One fruit press, in the same situation in which exactly 3 fruit presses extract the juice, and the juice to extract totals exactly 792 litres, and all fruit presses run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, extracts exactly 4 litres of juice per minute.
How many minutes does it take to extract all the juice? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All fruit presses run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The juice to extract totals exactly 264 litres. One fruit press extracts exactly 4 litres of juice per minute. Exactly 3 fruit presses extract the juice.
How many minutes does it take to extract all the juice? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## independent_glass_polishing

독립 연마 헤드의 유리 연마; split `discovery`.

World `ctwr19v2_g6_07`: N=3, r=1, J=66; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 polishing heads work on the glass. One polishing head polishes exactly 1 square metre of glass per minute. The glass area to polish totals exactly 66 square metres. All polishing heads run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to polish all the glass? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One polishing head, in the same situation in which exactly 3 polishing heads work on the glass, and the glass area to polish totals exactly 66 square metres, and all polishing heads run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, polishes exactly 1 square metre of glass per minute.
How many minutes does it take to polish all the glass? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One polishing head, in the same situation in which exactly 3 polishing heads work on the glass, and the glass area to polish totals exactly 198 square metres, and all polishing heads run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, polishes exactly 1 square metre of glass per minute.
How many minutes does it take to polish all the glass? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All polishing heads run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The glass area to polish totals exactly 66 square metres. One polishing head polishes exactly 1 square metre of glass per minute. Exactly 3 polishing heads work on the glass.
How many minutes does it take to polish all the glass? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## independent_salt_grinding

독립 분쇄기의 소금 분쇄; split `calibration`.

World `ctwr19v2_g7_07`: N=3, r=2, J=132; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 grinders work on the salt. One grinder grinds exactly 2 kilograms of salt per minute. The salt to grind totals exactly 132 kilograms. All grinders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to grind all the salt? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One grinder, in the same situation in which exactly 3 grinders work on the salt, and the salt to grind totals exactly 132 kilograms, and all grinders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, grinds exactly 2 kilograms of salt per minute.
How many minutes does it take to grind all the salt? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One grinder, in the same situation in which exactly 3 grinders work on the salt, and the salt to grind totals exactly 396 kilograms, and all grinders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, grinds exactly 2 kilograms of salt per minute.
How many minutes does it take to grind all the salt? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All grinders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The salt to grind totals exactly 132 kilograms. One grinder grinds exactly 2 kilograms of salt per minute. Exactly 3 grinders work on the salt.
How many minutes does it take to grind all the salt? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.

## independent_clay_extrusion

독립 압출기의 점토 압출; split `discovery`.

World `ctwr19v2_g8_07`: N=3, r=3, J=198; gold=22, lure=66, CF gold=66.

### control

```text
Exactly 3 clay extruders produce the rods. One clay extruder extrudes exactly 3 centimetres of clay rod per minute. The clay rods to produce total exactly 198 centimetres. All clay extruders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks.
How many minutes does it take to produce all the clay rods? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One clay extruder, in the same situation in which exactly 3 clay extruders produce the rods, and the clay rods to produce total exactly 198 centimetres, and all clay extruders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, extrudes exactly 3 centimetres of clay rod per minute.
How many minutes does it take to produce all the clay rods? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One clay extruder, in the same situation in which exactly 3 clay extruders produce the rods, and the clay rods to produce total exactly 594 centimetres, and all clay extruders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks, extrudes exactly 3 centimetres of clay rod per minute.
How many minutes does it take to produce all the clay rods? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All clay extruders run at that constant rate, start together, and share the job equally, with no delays or shared bottlenecks. The clay rods to produce total exactly 198 centimetres. One clay extruder extrudes exactly 3 centimetres of clay rod per minute. Exactly 3 clay extruders produce the rods.
How many minutes does it take to produce all the clay rods? Give only an exact integer or an exact fraction a/b; do not round.
```

At workforce_fact_end, C has read the worker-count fact. T/CF additionally contain an unfinished rate-subject fragment; their rate predicate is still in the future. Exact per-anchor prefix scopes are in the JSON.
