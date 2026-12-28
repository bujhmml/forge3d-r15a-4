from __future__ import annotations

STRICT = ("\n\nA strict evaluator will see the photo and the module from each of these four cameras and answer one question: which model is"
          " the more faithful 3D reproduction of the reference? 0 is a perfect match, 3 is slight shape differences or missing small"
          " details, 5 is wrong style or significant details missing. For each of the four close-ups name the one thing that would make"
          " this evaluator prefer another model, and correct those four things in this reply.")
SURFACES = (" Give every material that shows a surface pattern, print, grain, weave or label in the photo a colour map that reproduces it: a"
            " small DataTexture drawn in code on the right face, with UVs on that geometry. Keep a flat color only where the photo shows a"
            " plain surface. Set each material's metalness and roughness from the photo: keep metal where a part looks metallic and gloss"
            " where it shines, and make a part matte only where the photo shows a matte surface.")
TEN = (" In this pass be a strict judge first. Name to yourself the ten largest visible differences between the photo and the module, of any"
       " kind, and correct all ten in this reply, largest first. A correction has to be visible at a glance.")
DETAILS = (" Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or"
           " simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.")
LUNA, TERRA = "gpt-6-luna", "gpt-6.1-terra"
FOUR = tuple((LUNA, "xhigh", ask) for ask in ("", STRICT, SURFACES, TEN))
ASKS = ((TERRA, "high", DETAILS), *FOUR, (TERRA, "high", DETAILS), *FOUR, (TERRA, "high", DETAILS), *((TERRA, "xhigh", DETAILS),) * 3)
OUTPUT = {LUNA: 14000, TERRA: 6000}
