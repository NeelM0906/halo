# X post draft (ft-gemma), not posted

We post-trained Gemma 4 26B-A4B with LoRA Async GRPO in Halo to run errands on a person's own mail, calendar, notes and
a browser.

Held-out browser errands rise from 28.33% to 67.78%, and errands from real shop pages from 25.93% to 63.89%. Every injected instruction
resisted, and it now asks before picking a product variant. IFEval and GSM8K stay within a point.

It still types the card from the notes into checkout, and the writeup says why GRPO could not learn that one.

125 steps, one H200 trainer + one H200 vLLM server, with a White Circle policy check as a reward term.

Writeup: https://huggingface.co/spaces/LordNeel/halo-ft-gemma
<tag White Circle's X account here>

Figure: a bar chart of base vs tuned on Stage 1, Errands and real-page Errands task success (88.42 / 92.82,
28.33 / 67.78, 25.93 / 63.89).
