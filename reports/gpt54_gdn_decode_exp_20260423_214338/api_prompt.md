You are choosing CUDA optimization branches for FlashInfer-Bench GDN decode.
      Return JSON only, no markdown.

      Model/runtime requirement:
      - model: gpt-5.4
      - reasoning effort: xhigh
      - store: false

      Task:
      - `gdn_decode_qk4_v8_d128_k_last`
      - Parent solution: `gdn_decode_cuda_warp8`
      - GPU now: RTX 4090 / sm_89
      - Future target: B200 / sm_100a
      - Bottleneck model: memory-bound state update, one warp per K=128 state row.
      - Preserve signature, dtypes, output/new_state semantics, and k-last state layout.

      Allowed bases:
      - gdn_decode_cuda_warp4
      - gdn_decode_cuda_warp8
      - gdn_decode_cuda_warp16

      Allowed transforms:
      - fma_update: replace old_state - k*old_v + k*new_v with fmaf(k, new_v-old_v, old_state)
      - launch_bounds: add CUDA launch bounds for fixed block size
      - fast_exp: use approximate __expf for gate exponentials

      Return exactly:
      {
        "variants": [
          {
            "name_suffix": "short_snake_case",
            "base": "gdn_decode_cuda_warp8",
            "transforms": ["fma_update", "launch_bounds"],
            "hypothesis": "short reason"
          }
        ]
      }

      Constraints:
      - Choose 3 variants.
      - Prefer correctness-preserving variants first.
      - Do not invent transforms outside the allowed list.
      - At least one variant should be conservative.

      Previous measured variants:
      [
{
  "batch_size": 1,
  "naive_ms": 0.011387360095977784,
  "parallel_ms": 0.011263999938964844,
  "warp4_ms": 0.011325119733810425,
  "warp8_ms": 0.011013120412826538,
  "warp16_ms": 0.011315200328826904,
  "flashinfer_ms": 0.016737279891967775,
  "naive_over_parallel": 1.0109517185441566,
  "parallel_over_warp4": 0.9946031656810557,
  "parallel_over_warp8": 1.0227800583970839,
  "parallel_over_warp16": 0.9954750787989479,
  "flashinfer_over_parallel": 1.4859090893697149,
  "flashinfer_over_warp4": 1.477889884201373,
  "flashinfer_over_warp8": 1.5197581851983148,
  "flashinfer_over_warp16": 1.4791854678283898,
  "parallel_over_flashinfer": 0.6729886822511967,
  "warp4_over_flashinfer": 0.6766403983747296,
  "warp8_over_flashinfer": 0.6579994171043132,
  "warp16_over_flashinfer": 0.6760477450255864,
  "parallel_vs_naive_output_max_abs": 0.00048828125,
  "parallel_vs_naive_state_max_abs": 1.71661376953125e-05,
  "warp4_vs_naive_output_max_abs": 3.814697265625e-06,
  "warp4_vs_naive_state_max_abs": 1.71661376953125e-05,
  "warp8_vs_naive_output_max_abs": 3.814697265625e-06,
  "warp8_vs_naive_state_max_abs": 1.71661376953125e-05,
  "warp16_vs_naive_output_max_abs": 3.814697265625e-06,
  "warp16_vs_naive_state_max_abs": 1.71661376953125e-05
},
{
  "batch_size": 2,
  "naive_ms": 0.012533760070800782,
  "parallel_ms": 0.011480159759521484,
  "warp4_ms": 0.011433440446853637,
  "warp8_ms": 0.011622400283813476,
  "warp16_ms": 0.011125919818878173,
  "flashinfer_ms": 0.015969280004501343,
  "naive_over_parallel": 1.091775753417147,
  "parallel_over_warp4": 1.0040861989779029,
  "parallel_over_warp8": 0.9877615190650343,
  "parallel_over_warp16": 1.031839159944533,
  "flashinfer_over_parallel": 1.3910329071210568,
  "flashinfer_over_warp4": 1.396716944364364,
  "flashinfer_over_warp8": 1.3740087774073457,
  "flashinfer_over_warp16": 1.4353222263389926,
  "parallel_over_flashinfer": 0.7188902540556313,
  "warp4_over_flashinfer": 0.7159646799123589,
  "warp8_over_flashinfer": 0.7277973885195457,
  "warp16_over_flashinfer": 0.6967076672049117,
  "parallel_vs_naive_output_max_abs": 0.0,
  "parallel_vs_naive_state_max_abs": 2.384185791015625e-05,
  "warp4_vs_naive_output_max_abs": 0.0,
  "warp4_vs_naive_state_max_abs": 2.574920654296875e-05,
  "warp8_vs_naive_output_max_abs": 0.0,
  "warp8_vs_naive_state_max_abs": 2.574920654296875e-05,
  "warp16_vs_naive_output_max_abs": 0.0,
  "warp16_vs_naive_state_max_abs": 2.574920654296875e-05
},
{
  "batch_size": 4,
  "naive_ms": 0.021155359745025634,
  "parallel_ms": 0.011499520540237427,
  "warp4_ms": 0.011289600133895874,
  "warp8_ms": 0.01109503984451294,
  "warp16_ms": 0.011274240016937255,
  "flashinfer_ms": 0.01787392020225525,
  "naive_over_parallel": 1.8396731995044417,
  "parallel_over_warp4": 1.0185941400804168,
  "parallel_over_warp8": 1.036455993073745,
  "parallel_over_warp16": 1.0199818810812733,
  "flashinfer_over_parallel": 1.5543187335257556,
  "flashinfer_over_warp4": 1.5832199537865494,
  "flashinfer_over_warp8": 1.6109829665095623,
  "flashinfer_over_warp16": 1.5853769456214624,
  "parallel_over_flashinfer": 0.643368685219176,
  "warp4_over_flashinfer": 0.631624176797623,
  "warp8_over_flashinfer": 0.6207390275309062,
  "warp16_over_flashinfer": 0.6307648176427868,
  "parallel_vs_naive_output_max_abs": 7.62939453125e-06,
  "parallel_vs_naive_state_max_abs": 2.288818359375e-05,
  "warp4_vs_naive_output_max_abs": 0.0009765625,
  "warp4_vs_naive_state_max_abs": 1.9073486328125e-05,
  "warp8_vs_naive_output_max_abs": 0.0009765625,
  "warp8_vs_naive_state_max_abs": 1.9073486328125e-05,
  "warp16_vs_naive_output_max_abs": 0.0009765625,
  "warp16_vs_naive_state_max_abs": 1.9073486328125e-05
},
{
  "batch_size": 8,
  "naive_ms": 0.038685760498046874,
  "parallel_ms": 0.011315519809722901,
  "warp4_ms": 0.011545599699020385,
  "warp8_ms": 0.011627520322799683,
  "warp16_ms": 0.012083200216293334,
  "flashinfer_ms": 0.0164300799369812,
  "naive_over_parallel": 3.4188230985911927,
  "parallel_over_warp4": 0.9800720711530466,
  "parallel_over_warp8": 0.973167063620177,
  "parallel_over_warp16": 0.9364671285066293,
  "flashinfer_over_parallel": 1.4519951547310797,
  "flashinfer_over_warp4": 1.4230598986014777,
  "flashinfer_over_warp8": 1.4130338611203694,
  "flashinfer_over_warp16": 1.359745733156553,
  "parallel_over_flashinfer": 0.6887075323506898,
  "warp4_over_flashinfer": 0.7027111093375319,
  "warp8_over_flashinfer": 0.7076971242622012,
  "warp16_over_flashinfer": 0.7354316146141316,
  "parallel_vs_naive_output_max_abs": 0.001953125,
  "parallel_vs_naive_state_max_abs": 2.09808349609375e-05,
  "warp4_vs_naive_output_max_abs": 0.001953125,
  "warp4_vs_naive_state_max_abs": 2.288818359375e-05,
  "warp8_vs_naive_output_max_abs": 0.001953125,
  "warp8_vs_naive_state_max_abs": 2.288818359375e-05,
  "warp16_vs_naive_output_max_abs": 0.001953125,
  "warp16_vs_naive_state_max_abs": 2.288818359375e-05
},
{
  "batch_size": 16,
  "naive_ms": 0.07370287895202637,
  "parallel_ms": 0.017049599885940552,
  "warp4_ms": 0.011463680267333985,
  "warp8_ms": 0.011192320585250855,
  "warp16_ms": 0.01105936050415039,
  "flashinfer_ms": 0.017956160306930542,
  "naive_over_parallel": 4.322850943429075,
  "parallel_over_warp4": 1.4872710585381355,
  "parallel_over_warp8": 1.5233301937766481,
  "parallel_over_warp16": 1.5416442821935432,
  "flashinfer_over_parallel": 1.0531719469697092,
  "flashinfer_over_warp4": 1.5663521563923084,
  "flashinfer_over_warp8": 1.6043286260574967,
  "flashinfer_over_warp16": 1.6236165102124938,
  "parallel_over_flashinfer": 0.9495125680828276,
  "warp4_over_flashinfer": 0.6384260371583643,
  "warp8_over_flashinfer": 0.6233136925677231,
  "warp16_over_flashinfer": 0.6159089869498329,
  "parallel_vs_naive_output_max_abs": 3.0517578125e-05,
  "parallel_vs_naive_state_max_abs": 1.9073486328125e-05,
  "warp4_vs_naive_output_max_abs": 3.0517578125e-05,
  "warp4_vs_naive_state_max_abs": 2.288818359375e-05,
  "warp8_vs_naive_output_max_abs": 3.0517578125e-05,
  "warp8_vs_naive_state_max_abs": 2.288818359375e-05,
  "warp16_vs_naive_output_max_abs": 3.0517578125e-05,
  "warp16_vs_naive_state_max_abs": 2.288818359375e-05
},
{
  "batch_size": 32,
  "naive_ms": 0.1438003158569336,
  "parallel_ms": 0.03189680099487305,
  "warp4_ms": 0.011924639940261841,
  "warp8_ms": 0.01165824055671692,
  "warp16_ms": 0.011494400501251221,
  "flashinfer_ms": 0.01767359972000122,
  "naive_over_parallel": 4.508298994624804,
  "parallel_over_warp4": 2.6748649145520997,
  "parallel_over_warp8": 2.7359875480091755,
  "parallel_over_warp16": 2.7749860457186024,
  "flashinfer_over_parallel": 0.5540869042899317,
  "flashinfer_over_warp4": 1.4821076198979257,
  "flashinfer_over_warp8": 1.5159748706522047,
  "flashinfer_over_warp16": 1.5375834275199793,
  "parallel_over_flashinfer": 1.8047710426968324,
  "warp4_over_flashinfer": 0.6747148362066117,
  "warp8_over_flashinfer": 0.6596415411356908,
  "warp16_over_flashinfer": 0.6503712137512656,
  "parallel_vs_naive_output_max_abs": 0.03125,
  "parallel_vs_naive_state_max_abs": 2.6702880859375e-05,
  "warp4_vs_naive_output_max_abs": 0.001953125,
  "warp4_vs_naive_state_max_abs": 2.6702880859375e-05,
  "warp8_vs_naive_output_max_abs": 0.001953125,
  "warp8_vs_naive_state_max_abs": 2.6702880859375e-05,
  "warp16_vs_naive_output_max_abs": 0.001953125,
  "warp16_vs_naive_state_max_abs": 2.6702880859375e-05
},
{
  "batch_size": 64,
  "naive_ms": 0.2840883255004883,
  "parallel_ms": 0.06160895824432373,
  "warp4_ms": 0.02104896068572998,
  "warp8_ms": 0.02073616027832031,
  "warp16_ms": 0.020643839836120604,
  "flashinfer_ms": 0.018734079599380494,
  "naive_over_parallel": 4.6111528841937925,
  "parallel_over_warp4": 2.92693587888599,
  "parallel_over_warp8": 2.9710880615026882,
  "parallel_over_warp16": 2.9843749386451988,
  "flashinfer_over_parallel": 0.3040804476044932,
  "flashinfer_over_warp4": 0.8900239721613026,
  "flashinfer_over_warp8": 0.9034497876141034,
  "flashinfer_over_warp16": 0.907490067162864,
  "parallel_over_flashinfer": 3.288603420173417,
  "warp4_over_flashinfer": 1.1235652423739055,
  "warp8_over_flashinfer": 1.1068683768700345,
  "warp16_over_flashinfer": 1.101940435696839,
  "parallel_vs_naive_output_max_abs": 0.0078125,
  "parallel_vs_naive_state_max_abs": 4.57763671875e-05,
  "warp4_vs_naive_output_max_abs": 0.0078125,
  "warp4_vs_naive_state_max_abs": 4.57763671875e-05,
  "warp8_vs_naive_output_max_abs": 0.0078125,
  "warp8_vs_naive_state_max_abs": 4.57763671875e-05,
  "warp16_vs_naive_output_max_abs": 0.0078125,
  "warp16_vs_naive_state_max_abs": 4.57763