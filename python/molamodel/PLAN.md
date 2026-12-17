# MolaModel viewer plan

| Step | Working example | What to verify |
| --- | --- | --- |
| 1. Attention | Pretrained Qwen3-0.6B, eager attention | Export every layer and head from one prompt. Check the original tensor against the archive. Select a query, inspect keys and compare heads. |
| 2. Point clouds | PointNet-style classifier on synthetic furniture | Orbit an XYZ sample. Compare the input and the score change when each voxel is replaced. |
| 3. Video | 3D convolutional classifier on synthetic motion | Scrub through the clip. Align frame occlusion scores with the frame indices and playback time. |
| 4. Audio | 1D convolutional classifier on synthetic signals | Listen locally. Compare waveform, frequency content and window occlusion on one time axis. |
| 5. Release checks | Standalone HTML, notebooks and loopback viewer | Check output without a network connection. Test missing inputs, array shapes, numeric results, bundled assets and controls. |

Use the same compact tabs, Geist type and inspector as the graph viewer. Keep input previews opt-in. Show the unit and reference for each score. Use deterministic generated training data for the three small classifiers. Their results demonstrate the viewer and do not measure performance on real-world data.
