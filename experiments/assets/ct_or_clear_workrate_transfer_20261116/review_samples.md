# Fresh work-rate transfer bank: six examples

No LLM/API calls. Every example below has a syntax-matched CF whose gold is the original trap lure.

## snowplow_roadway_distance

Spatial clearance over disjoint road lengths with explicit travel and overlap assumptions; not the old discrete packing, baking, printing, review, data-lane or hose frame.

World `ctwr16_g1_01`. Original gold `4`, lure `8`; CF gold `8`.

### control

```text
The disjoint roadway sections have a combined length of exactly 24 kilometres. The road authority activates exactly 2 autonomous snowplows for this job. One active autonomous snowplow has a constant clearing rate of exactly 3 kilometres of roadway per hour. Every active snowplow has that same constant rate and starts clearing at time zero; the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks.
How many hours after time zero will all the specified roadway be cleared? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
One active autonomous snowplow, in the same situation in which every active snowplow has that same constant rate and starts clearing at time zero, and the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks, and the road authority activates exactly 2 autonomous snowplows for this job, and the disjoint roadway sections have a combined length of exactly 24 kilometres, has a constant clearing rate of exactly 3 kilometres of roadway per hour.
How many hours after time zero will all the specified roadway be cleared? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
One active autonomous snowplow, in the same situation in which every active snowplow has that same constant rate and starts clearing at time zero, and the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks, and the road authority activates exactly 2 autonomous snowplows for this job, and the disjoint roadway sections have a combined length of exactly 48 kilometres, has a constant clearing rate of exactly 3 kilometres of roadway per hour.
How many hours after time zero will all the specified roadway be cleared? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
Every active snowplow has that same constant rate and starts clearing at time zero; the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks. One active autonomous snowplow has a constant clearing rate of exactly 3 kilometres of roadway per hour. The road authority activates exactly 2 autonomous snowplows for this job. The disjoint roadway sections have a combined length of exactly 24 kilometres.
How many hours after time zero will all the specified roadway be cleared? Give only an exact integer or an exact fraction a/b; do not round.
```

## ultraviolet_energy_collection

Additive continuous energy accumulation from independent sources; no indivisible jobs or batch-completion interpretation.

World `ctwr16_g2_01`. Original gold `7`, lure `21`; CF gold `21`.

### control

```text
All active lamps are identical, operate independently at the stated constant rate, and start at time zero; their energy outputs add exactly, each contributes an equal share of the requirement, and the collector accepts all outputs simultaneously without saturation, loss, setup time, or a shared power bottleneck. The constant energy output of one active ultraviolet lamp is exactly 7 joules per second. Exactly 3 ultraviolet lamps feed the energy collector during this run. The collector must receive a total of exactly 147 joules.
After how many seconds will the collector have received the required total energy? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
The constant energy output of one active ultraviolet lamp, in the same situation in which the collector must receive a total of exactly 147 joules, and exactly 3 ultraviolet lamps feed the energy collector during this run, and all active lamps are identical, operate independently at the stated constant rate, and start at time zero, and their energy outputs add exactly, each contributes an equal share of the requirement, and the collector accepts all outputs simultaneously without saturation, loss, setup time, or a shared power bottleneck, is exactly 7 joules per second.
After how many seconds will the collector have received the required total energy? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
The constant energy output of one active ultraviolet lamp, in the same situation in which the collector must receive a total of exactly 441 joules, and exactly 3 ultraviolet lamps feed the energy collector during this run, and all active lamps are identical, operate independently at the stated constant rate, and start at time zero, and their energy outputs add exactly, each contributes an equal share of the requirement, and the collector accepts all outputs simultaneously without saturation, loss, setup time, or a shared power bottleneck, is exactly 7 joules per second.
After how many seconds will the collector have received the required total energy? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
The collector must receive a total of exactly 147 joules. Exactly 3 ultraviolet lamps feed the energy collector during this run. The constant energy output of one active ultraviolet lamp is exactly 7 joules per second. All active lamps are identical, operate independently at the stated constant rate, and start at time zero; their energy outputs add exactly, each contributes an equal share of the requirement, and the collector accepts all outputs simultaneously without saturation, loss, setup time, or a shared power bottleneck.
After how many seconds will the collector have received the required total energy? Give only an exact integer or an exact fraction a/b; do not round.
```

## conveyor_grain_mass_transfer

Continuous mass transport with separate supply piles and independent motors; quantities, causal assumptions, rate frame and completion query differ from the old volume-flow hose examples.

World `ctwr16_g3_01`. Original gold `12`, lure `48`; CF gold `48`.

### control

```text
The mass flow rate of any one active conveyor belt is exactly 13 kilograms of grain per minute. Every belt maintains that same constant rate and starts at time zero; the grain is divided into equal separate piles, one per belt, each belt has its own motor and loading point, all grain is available at the start, and receiving space is unlimited with no setup, interference, or shared bottleneck. The transfer system operates exactly 4 independent conveyor belts. The separate piles contain exactly 624 kilograms of grain in total.
How many minutes elapse before the full specified grain mass has reached the receiving bin? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
The mass flow rate of any one active conveyor belt, in the same situation in which the separate piles contain exactly 624 kilograms of grain in total, and the transfer system operates exactly 4 independent conveyor belts, and every belt maintains that same constant rate and starts at time zero, and the grain is divided into equal separate piles, one per belt, each belt has its own motor and loading point, all grain is available at the start, and receiving space is unlimited with no setup, interference, or shared bottleneck, is exactly 13 kilograms of grain per minute.
How many minutes elapse before the full specified grain mass has reached the receiving bin? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
The mass flow rate of any one active conveyor belt, in the same situation in which the separate piles contain exactly 2496 kilograms of grain in total, and the transfer system operates exactly 4 independent conveyor belts, and every belt maintains that same constant rate and starts at time zero, and the grain is divided into equal separate piles, one per belt, each belt has its own motor and loading point, all grain is available at the start, and receiving space is unlimited with no setup, interference, or shared bottleneck, is exactly 13 kilograms of grain per minute.
How many minutes elapse before the full specified grain mass has reached the receiving bin? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
The separate piles contain exactly 624 kilograms of grain in total. The transfer system operates exactly 4 independent conveyor belts. Every belt maintains that same constant rate and starts at time zero; the grain is divided into equal separate piles, one per belt, each belt has its own motor and loading point, all grain is available at the start, and receiving space is unlimited with no setup, interference, or shared bottleneck. The mass flow rate of any one active conveyor belt is exactly 13 kilograms of grain per minute.
How many minutes elapse before the full specified grain mass has reached the receiving bin? Give only an exact integer or an exact fraction a/b; do not round.
```

## laser_resin_volume_ablation

Continuous subtractive manufacturing over separate material volumes, with thermal and power assumptions stated; not discrete object production.

World `ctwr16_g4_01`. Original gold `18`, lure `90`; CF gold `90`.

### control

```text
The separate resin portions have a total removable volume of exactly 450 cubic millimetres. Every active head has that same constant removal rate, works independently, and starts at time zero; equal resin volumes are assigned to separate heads, every assigned volume is available immediately, the heads have independent power supplies, and there is no heating interference, setup time, or shared bottleneck. The volume of resin removed by one active laser head in one second is exactly 5 cubic millimetres. Exactly 5 laser heads are assigned to the ablation job.
How many seconds are required to remove the entire specified resin volume? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
The volume of resin removed by one active laser head in one second, in the same situation in which exactly 5 laser heads are assigned to the ablation job, and every active head has that same constant removal rate, works independently, and starts at time zero, and equal resin volumes are assigned to separate heads, every assigned volume is available immediately, the heads have independent power supplies, and there is no heating interference, setup time, or shared bottleneck, and the separate resin portions have a total removable volume of exactly 450 cubic millimetres, is exactly 5 cubic millimetres.
How many seconds are required to remove the entire specified resin volume? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
The volume of resin removed by one active laser head in one second, in the same situation in which exactly 5 laser heads are assigned to the ablation job, and every active head has that same constant removal rate, works independently, and starts at time zero, and equal resin volumes are assigned to separate heads, every assigned volume is available immediately, the heads have independent power supplies, and there is no heating interference, setup time, or shared bottleneck, and the separate resin portions have a total removable volume of exactly 2250 cubic millimetres, is exactly 5 cubic millimetres.
How many seconds are required to remove the entire specified resin volume? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
Exactly 5 laser heads are assigned to the ablation job. The volume of resin removed by one active laser head in one second is exactly 5 cubic millimetres. Every active head has that same constant removal rate, works independently, and starts at time zero; equal resin volumes are assigned to separate heads, every assigned volume is available immediately, the heads have independent power supplies, and there is no heating interference, setup time, or shared bottleneck. The separate resin portions have a total removable volume of exactly 450 cubic millimetres.
How many seconds are required to remove the entire specified resin volume? Give only an exact integer or an exact fraction a/b; do not round.
```

## drone_disjoint_area_mapping

Coverage of disjoint continuous areas by mobile agents, with launch, travel, battery and overlap ambiguity explicitly excluded.

World `ctwr16_g5_01`. Original gold `25`, lure `150`; CF gold `150`.

### control

```text
The survey deploys exactly 6 drones. Each active survey drone completes exactly 11 hectares of mapping per hour at a constant rate. The disjoint areas cover exactly 1650 hectares in total. All active drones have the same stated rate, are already in position, and begin mapping at time zero; the survey is divided into equal disjoint areas, one per drone, every area is accessible immediately, and there is no overlap, travel overhead, battery stop, interference, or shared communication bottleneck.
After how many hours will the entire specified survey area have been mapped? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
Each active survey drone, in the same situation in which all active drones have the same stated rate, are already in position, and begin mapping at time zero, and the survey is divided into equal disjoint areas, one per drone, every area is accessible immediately, and there is no overlap, travel overhead, battery stop, interference, or shared communication bottleneck, and the disjoint areas cover exactly 1650 hectares in total, and the survey deploys exactly 6 drones, completes exactly 11 hectares of mapping per hour at a constant rate.
After how many hours will the entire specified survey area have been mapped? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
Each active survey drone, in the same situation in which all active drones have the same stated rate, are already in position, and begin mapping at time zero, and the survey is divided into equal disjoint areas, one per drone, every area is accessible immediately, and there is no overlap, travel overhead, battery stop, interference, or shared communication bottleneck, and the disjoint areas cover exactly 9900 hectares in total, and the survey deploys exactly 6 drones, completes exactly 11 hectares of mapping per hour at a constant rate.
After how many hours will the entire specified survey area have been mapped? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
All active drones have the same stated rate, are already in position, and begin mapping at time zero; the survey is divided into equal disjoint areas, one per drone, every area is accessible immediately, and there is no overlap, travel overhead, battery stop, interference, or shared communication bottleneck. The disjoint areas cover exactly 1650 hectares in total. Each active survey drone completes exactly 11 hectares of mapping per hour at a constant rate. The survey deploys exactly 6 drones.
After how many hours will the entire specified survey area have been mapped? Give only an exact integer or an exact fraction a/b; do not round.
```

## linguist_independent_passages

Text-production rate per word with explicit dependency-free passages and balanced whole-word assignments, rather than the old document-review completion frame.

World `ctwr16_g6_01`. Original gold `4`, lure `8`; CF gold `8`.

### control

```text
The steady translation rate of each active linguist is exactly 60 words per hour. Exactly 2 linguists work on the passage collection. The independent passages contain exactly 480 words in total. Every linguist sustains the same stated constant rate and starts at time zero; the collection consists of equally long independent passages, each linguist receives the same whole number of words, all terminology is supplied in advance, and there is no dependency, coordination, revision, break, setup time, or shared bottleneck.
How many hours does the team need to translate the entire passage collection? Give only an exact integer or an exact fraction a/b; do not round.
```

### trap

```text
The steady translation rate of each active linguist, in the same situation in which every linguist sustains the same stated constant rate and starts at time zero, and the collection consists of equally long independent passages, each linguist receives the same whole number of words, all terminology is supplied in advance, and there is no dependency, coordination, revision, break, setup time, or shared bottleneck, and the independent passages contain exactly 480 words in total, and exactly 2 linguists work on the passage collection, is exactly 60 words per hour.
How many hours does the team need to translate the entire passage collection? Give only an exact integer or an exact fraction a/b; do not round.
```

### counterfactual

```text
The steady translation rate of each active linguist, in the same situation in which every linguist sustains the same stated constant rate and starts at time zero, and the collection consists of equally long independent passages, each linguist receives the same whole number of words, all terminology is supplied in advance, and there is no dependency, coordination, revision, break, setup time, or shared bottleneck, and the independent passages contain exactly 960 words in total, and exactly 2 linguists work on the passage collection, is exactly 60 words per hour.
How many hours does the team need to translate the entire passage collection? Give only an exact integer or an exact fraction a/b; do not round.
```

### paraphrase

```text
Every linguist sustains the same stated constant rate and starts at time zero; the collection consists of equally long independent passages, each linguist receives the same whole number of words, all terminology is supplied in advance, and there is no dependency, coordination, revision, break, setup time, or shared bottleneck. The independent passages contain exactly 480 words in total. Exactly 2 linguists work on the passage collection. The steady translation rate of each active linguist is exactly 60 words per hour.
How many hours does the team need to translate the entire passage collection? Give only an exact integer or an exact fraction a/b; do not round.
```
