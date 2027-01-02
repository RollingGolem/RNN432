# Follow-up tests by question

> Use the original event numbers to find the predictions, measurements and checks behind each finding.

Use `python -m az.swarm event` with these entries from the [experiment index](evidence.md).

| Question | Design and results |
|---|---|
| [Which way will early weights move?](findings/formation.md) | 194, 208, 229, 273 |
| [How far can one-input clues go?](findings/utility.md) | 323, 333, 391, 409, 445, 513 |
| [Which choices require interactions?](findings/choices.md) | 478, 484, 535, 545, 561 |
| [How does gradient noise change the answer?](findings/moments.md) | 458, 459, 466, 520, 605 |
| [Can we predict the effect of smoothing?](findings/balanced.md) | 579, 606, 609, 648, 654 |
| [Which connections transmit the lesson?](findings/paths.md) | 704, 709, 735, 762, 775 |
| [Why do connections move against their first gradient?](findings/redirect.md) | 790, 803, 817, 829, 871 |
| [What can momentum predict?](findings/momentum.md) | 844, 873, 890, 943 |
| [How do units learn position?](findings/position.md) | 952, 985, 991, 1029, 1058, 1061 |
| [How does a change of batch propagate?](findings/pulse.md) | 982, 1012, 1018, 1024, 1037, 1269 |
| [Which derivative changes matter?](findings/jumps.md) | 1083, 1103, 1125 |
| [Which perturbations spread?](findings/spread.md) | 1188, 1189, 1211, 1281 |
| [When do the two gates overlap?](findings/overlap.md) | 1636, 1644, 1654 |
| [What triggers oscillations?](findings/stability.md) | 1828, 1846, 1879 |
| [Can one pulse locate an incoming signal?](findings/gate_memory.md) | 1397, 1413 |
| [Which unit becomes the receiver?](findings/assignment.md) | 1293, 1306, 1434, 1932 |
| [What changes after exchanging the outputs?](findings/readout.md) | 1617, 1901, 2065, 2033, 2082 |
| [Does the strongest edge do the most damage?](findings/assignment.md#does-the-largest-delayed-signal-deserve-special-protection) | 1764, 1823, 1896, 1945 |
| [How does one weight affect another?](findings/connections.md) | 1504, 1596, 1941, 1985, 1994, 2068 |
| [Where does training history survive?](findings/schedule.md) | 1867, 1946, 1958, 2073 |
| [What must the last comparison overcome?](findings/training.md#why-can-the-right-comparison-still-lose) | 2190, 2191, 2193, 2194, 2197, 2200, 2202, 2225 |
| [How much transfers on ARC’s example?](angles/strata.md#what-does-this-establish-on-arcs-example) | 2123, 2124, 2129 |
| [What does exact integration add?](angles/strata.md#how-much-does-integrating-one-input-buy) | 2133, 2141, 2144, 2160, 2170 |
| [What does radial symmetry buy?](angles/rank.md#can-we-also-integrate-the-size-of-the-other-nine-inputs) | 2171, 2177, 2183, 2184, 2185, 2199 |
| [Which lower inputs cause bias?](findings/variance.md#what-can-we-discard-below-fourth-place) | 2229, 2243, 2249, 2252, 2261, 2264, 2269 |
| [Why does the scale matter?](findings/veto.md) | 2299, 2305, 2306, 2308, 2309, 2319, 2321, 2337, 2346, 2350, 2358 |
| [Which upper gaps need resolution?](findings/variance.md#which-gaps-need-resolution) | 2286, 2288, 2318 |
| [Can a constant preference explain the mistakes?](findings/order.md) | 2470, 2471, 2479, 2483 |
| [Would a higher record help?](findings/order.md#would-a-higher-record-fix-the-direction) | 2484, 2486, 2492, 2496, 2498 |
| [Do the gates have to match the prefix?](findings/order.md#do-the-gates-have-to-match-the-prefix) | 2499, 2500, 2501 |
| [When should we integrate the last leader?](angles/hybrid.md) | 2364, 2367, 2378, 2394 |
| [What do the public estimator calls cost?](../experiments/arc/README.md) | 2458, 2469 |
| [Which estimators beat sampling on new models and perturbations?](evidence/arc.md) | 2575, 2808, 2887, 2890 |
| [How much can initialization predict?](evidence/curricula.md) | 2648, 2693, 2764, 2783 |
| [Can training sets be optimized?](evidence/curricula.md#exact-extremes-for-two-inputs) | 2657, 2674, 2679, 2782, 2706, 2717, 2722, 2795 |
| [Can a decision integral beat every raw count?](evidence/symbolic.md) | 2656, 2671, 2677, 2728, 2733, 2778 |
| [Which of ten training rules teaches RNN432 fastest?](evidence/training_sets.md) | 2633, 2667, 2681, 2700, 2718, 2731, 2749, 2854 |
| [Do the chosen courses transfer to fresh continuations?](evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation) | 2865, 2870, 2873, 2888, 2889 |
| [How much does tracking the strongest rival explain?](evidence/competition.md) | 2761, 2771, 2777, 2825, 2838 |
| [When is the finish time decided?](findings/clock.md) | 2893, 2895, 2896, 2897 |
| [Which part carries the finish time?](findings/clock.md#which-part-carries-it) | 2900, 2901, 2902, 2903, 2904 |
| [Can we read the finish early?](findings/clock.md#can-we-read-it-early) | 2907, 2908, 2909, 2910, 2911 |
| [What must be kept for the fate to survive?](findings/clock.md#what-must-be-kept-for-the-fate-to-survive) | 2914, 2915, 2916 |
| [Do better networks owe it to units that switch off?](findings/fate.md#what-did-not-turn-out-to-be-the-cause) | 2919, 2920, 2921, 2922, 2929, 2931 |
| [Which traits cause later accuracy?](findings/fate.md#what-did-not-turn-out-to-be-the-cause) | 2925, 2926, 2930, 2932 |
| [Do splits of single units add up to the gap?](findings/fate.md#what-did-not-turn-out-to-be-the-cause) | 2935, 2936, 2937, 2938, 2939, 2940, 2941, 2942 |
| [Is there a compact cause?](findings/fate.md#what-did-not-turn-out-to-be-the-cause) | 2943, 2947, 2949, 3015 |
| [When is a network’s end settled?](findings/fate.md#when-is-it-settled-and-when-does-it-show) | 2948, 2950, 2959, 2961, 2963, 2970, 2983, 2995 |
| [Do late units help?](findings/fate.md#what-can-change-it) | 2952, 2956, 2958, 2975, 3001 |
| [Can heat undo a settled end?](findings/fate.md#can-a-settled-end-be-undone) | 2996, 2997, 3000, 3004, 3007, 3008, 3009, 3010 |
| [What must a calculation carry to see luck?](angles/leaders.md) | 3018, 3020, 3021, 3022, 3023, 3024, 3025, 3026, 3028, 3029 |
| [Do a few arrival orders hold the errors?](angles/leaders.md#where-does-it-fail) | 3030, 3032, 3033 |
| [Can one reading beat sampling, and a note cover every weight?](angles/reading.md) | 3115, 3117, 3118, 3119, 3120, 3121, 3123, 3124, 3125, 3126 |
| [How much can be deduced without running an input?](angles/races.md) | 3127, 3129, 3130, 3131, 3133, 3134, 3135, 3136 |
| [Can a short note replace sampling?](angles/note.md) | 3034, 3036, 3037, 3038, 3039, 3040, 3041, 3042, 3043, 3044, 3045, 3046, 3047, 3048, 3050, 3052, 3053, 3056, 3058, 3059, 3062, 3064, 3066, 3069, 3070, 3071 |
| [Does it converge, and can one note serve every noise level?](angles/note.md) | 3103, 3105, 3107, 3108, 3109, 3111, 3112, 3113, 3114 |
| [Without a fitted number, for a tenth of ARC’s training?](angles/note.md) | 3072, 3074, 3075, 3076, 3077, 3078, 3079, 3080, 3081, 3082, 3083, 3084, 3085, 3086, 3087, 3089, 3091, 3092, 3094, 3097, 3098, 3099, 3100, 3101, 3102 |
| [Can a note be kept during training?](angles/note.md#can-it-be-kept-during-training) | 3049, 3051, 3054, 3055, 3057, 3060, 3061, 3063, 3065, 3067, 3068 |
| [Does one clock predict every schedule?](findings/levers.md#one-clock-for-smooth-schedules) | 2966, 2980, 2981, 2982, 2984, 2989, 2990, 2994, 3002, 3003, 3005, 3012 |
| [Does noise drive learning?](findings/levers.md#is-noise-the-engine-or-the-cost) | 2985, 2991 |
| [What do other changes do?](findings/levers.md#what-do-other-changes-do) | 2973, 2974, 2979, 2988, 3013, 3016 |
