# Superseded: B1 CARPK results of 5 Dec 2026

These CARPK files (train-list scale selection and test) were produced before `disable_nms_time_limit()` was added to
`src/inference/tiled.py`. During these runs Ultralytics logged "NMS time limit exceeded" 20 times (eval_log_first_run.txt),
and in that case it returns no boxes for the remaining tiles of the batch, so some frames lost detections. They are
kept only as a record and are not reported. The DOTA val/test, COWC and PUCPR+ evaluations logged no such warning and
are unaffected. The CARPK step was re-run with the fix (same protocol, same factors, nothing else changed).
