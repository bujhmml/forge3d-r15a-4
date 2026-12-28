# Three.js from prompt photos

The first draft and every edit are written by gpt-6.3-astra and checked by gpt-6.2-sol, through the competition witness; photos taken at a slant
get extra guidance on pose, renders are compared with the photo each round, and the result follows the photo's camera height.
The first draft is written at high effort (`DRAFT_EFFORT` in `miner404/versions.py`).
When the photo shows a low object from above, the chosen module is pitched toward the camera before it is handed back
(renders only, no model calls; `miner404/tilt.py`).
No round rewrites the whole module: from round 1 on, short edits fix the most visible differences for as long as the credits allow
(`fit_late` in `miner404/pipeline.py`). These edits name the lines they change by number and a short check code instead of
quoting them; the finished blocks of a reply that stops at its output limit are used (`miner404/lineedit.py`).
When the first draft gives no usable module, gpt-6.2-sol writes the draft and rounds 1-5, and the edits start at round 6.
At the very end, if credits are left, one call compares the photo with the module at a few forward leans and picks the best
one; the module changes only when the object is not drawn smaller, and for a low object only when the answer is sure
(`miner404/leanpick.py`).

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The plan is in `miner404/versions.py`.

A comparer in NumPy (`miner404/picker.py`, weights in `miner404/weights`) reads the photo and the judge's four front views of two
versions and says which one is closer to the photo. It keeps or refuses every edit, leaves out the parts of an edit that make
the object less like the photo, and picks the lean and turn of the finished object. The credits the planner leaves go to one
more edit and to small ones (`miner404/rest.py`); each is kept only when the comparer prefers it. Before the last choice of the
lean, gpt-6.2-sol reads the height of the camera from the photo and from renders of the finished object (`miner404/camera.py`).

The object is also placed before the second and the third edit, not only at the end. The comparer looks for the lean and the turn in
which the four views are closest to the photo, in steps of 8 and 10 degrees and at most 38 and 40 degrees away from level and front,
starting from the lean that the photo's camera height suggests; the next edit is then written for the object in that stance. The
stance is one rotation of the whole object, added after the module's own code (`best_stance` in `miner404/pipeline.py`). No step
asks for another render once a photo has used 74 of them.

## Live run

```sh
uv venv --python 3.13 .venv-live
uv pip install --python .venv-live/bin/python -r requirements.txt
git clone --branch miner-runtime-v0.1.5 --depth 1 https://github.com/404-Repo/404-gen-subnet.git ../404-sdk
```

Create `witness.json` next to `main.py`, with `witness_url` set to `https://witness.subnet404.xyz` and
`proof_parameters` set to the absolute path of `404-sdk/witness-server/verifier/params`. Then:

```sh
.venv-live/bin/python main.py --prompts prompts.txt --seed PUBLISHED_SEED --wallet-name NAME --wallet-hotkey HOTKEY
```

## Credits

The base of this miner is shakespeare1630/whimbrel-skerry @ ff66966 (round 14, MIT License): its requests, steps, edit format and
credit planner. The comparer, the choice of parts and pose, the reading of the camera height, the use of the credits left and
the guards around them are by bujhmml. The rest of this section is the text of shakespeare1630/whimbrel-skerry about its own
sources; "our own" there means theirs.

This miner builds on Olauge-Secret/gadwall-tarn-wick @ 88d49dd (round 12). Changes from it: gpt-6.3 short edits from
round 1 on that name the lines they change by number, planned round by round from the credits left; planner costs
measured from recorded rounds on large photos; slow renders that succeed no longer count as failures; a final call
that chooses the object's forward lean. The late edit phase and its edits by line number follow ideas published in
Olauge-Secret/knot-gill-scar (round 13). The code is our own; parts of the request text for edits by line number are
adapted from there. The lean choice is adapted from `lean.py` in Olauge-Secret/knot-gill-scar and
bujhmml/forge3d-r13d-1 (round 13): the question, the answer format and the order of the sheets come from there, with
changes. The lean for tall objects and the check on the drawn size are our own. The settings of the late edits (one
request for all of them, the room a high edit needs, no closing edit) follow bottleneck-earbud/sanderling-tarn-wick
(round 13). The request text of the late edits is adapted from Olauge-Secret/knot-gill-scar (round 13); the code of
these settings is our own. The first draft by the model of the edits, with edits from round 1 on, is our own arrangement.

## Third-party code

`miner404/patch.py` and the SEARCH/REPLACE edit format are MIT-licensed third-party code (see `NOTICE.md`).
