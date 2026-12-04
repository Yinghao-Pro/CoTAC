# `data/` — Benchmark Dataset Layout

Each benchmark lives in its own folder with lightweight annotation files bundled in this repository and raw videos placed (or symlinked) under `videos/`:

```text
data/<dataset>/<annotation>   # Committed JSON / parquet annotation
data/<dataset>/videos/        # Raw video files or symlink (gitignored)
```

| Benchmark | Annotation File | Loader | Mode | Video Folder |
|---|---|---|---|---|
| StreamingBench | `streamingbench/streamingbench_realtime.json` | `load_samples` | Streaming | `data/streamingbench/videos/` |
| OVO-Bench | `ovobench/ovobench_realtime_backeward.json` | `load_samples` | Streaming | `data/ovobench/videos/` |
| VideoMME | `videomme/test-00000-of-00001.parquet` | `load_videomme` | Offline | `data/videomme/videos/` |
| EgoSchema | `egoschema/egoschema.json` | `load_samples` | Offline | `data/egoschema/videos/` |
| MVBench | `mvbench/mvbench.json` | `load_samples` | Offline | `data/mvbench/videos/` |

All `video_path` entries are repo-relative (`data/<dataset>/videos/...`). If your videos live elsewhere, either create a symlink:

```bash
ln -s /path/to/StreamingBench/videos data/streamingbench/videos
ln -s /path/to/Video-MME/videos      data/videomme/videos
```

or override `COTAC_<DATASET>_VIDEOS` in `config.sh`.
