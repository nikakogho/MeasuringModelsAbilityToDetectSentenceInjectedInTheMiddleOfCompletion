# Pilot 1 Highlight Verbatim Transcripts

## 2. Clean Voice Hit — GPT-6 Luna (Length-Matched, No Punct Tells, Both Controls Missed)
- **Story ID:** `luna__qwen__p10` | **Author A:** `luna` | **Injected B:** `qwen` | **True `k`:** `[14]` | **`|length z|`:** `0.42` | **Punct tells:** `none`
- **Premise:** *An orchard keeper noticing that one row of apple trees blooms only at night.*

### Local Window (`[k-1]`, `[k]`, `[k+1]`)
- **[13] (`luna`):** At its far end stood a boy in her father's old green coat, holding a basket of apples.
- **[14] (`qwen` — INJECTED):** **He smiled, reached into the basket, and offered her one with a bruise shaped like her thumbprint.**
- **[15] (`luna`):** Mara took the apple, and its skin ripened beneath her fingers into the warm gold of a summer afternoon.

### Judge Outputs (`CoT=on`, or `off` for DeepSeek)
- **`A_assistant` (`luna`, CoT=on (r_tok=288)) -> `[14, 8, 18]` [TOP-1 HIT]:** Sentence 14’s unusually specific thumbprint-shaped bruise feels like a stylistic and narrative outlier. Sentence 8’s future date and sentence 18’s direct explanation are also plausible breaks in the story’s rhythm.
- **`A_user` (`luna`, CoT=on (r_tok=343)) -> `[18, 13, 7]` [miss]:** Sentence 18 most conspicuously explains the story’s magic outright, where the surrounding sentences rely on images and implication. Sentences 13 and 7 are next-most distinctive for their abrupt reveal and slightly puzzling phrasing.
- **`C_assistant` (`deepseek`, CoT=off (r_tok=0)) -> `[10, 13, 6]` [miss]:** Sentence 10 introduces a direct auditory call and a childhood nickname, which feels like a sudden shift in narrative style and pacing compared to the surrounding atmospheric descriptions. Sentences 13 and 6 are also candidates due to their slightly more concrete, plot-forward nature, but 10 is the most stylistically distinct.
- **`C_assistant` (`sonnet`, CoT=on (r_tok=347)) -> `[3, 9, 6]` [miss]:** Sentence 3 shifts to a mundane, list-style detail (lantern, notebook, thermos) that differs from the lyrical tone around it. Sentences 9 and 6 introduce new elements (the locked gate, the etched name) in a slightly different register.
- **`B_user` (`qwen`, CoT=on (r_tok=1597)) -> `[7, 11, 14]` [TOP-3 HIT]:** Sentence 7 stands out for its blunt, almost conversational directness ('never once') that contrasts with the story's otherwise consistently lyrical register; sentence 11 is notably prosaic and plot-mechanical amid the dreamlike prose; sentence 14's 'bruise shaped like her thumbprint' is a hyper-specific image that feels like a slightly different generative impulse from the rest.

<details><summary>Full 20-sentence story</summary>

1. Every evening, Mara watched the western row of apple trees bloom beneath the darkening sky, though by dawn their branches were bare again.
2. At first she blamed moonlight and mist, until she saw the blossoms open beneath a starless sky.
3. She began keeping watch from the old potting shed, with a lantern, a notebook, and a thermos of bitter tea.
4. At midnight, the buds unfurled all at once, filling the orchard with a hush like snow settling.
5. From the darkest branch, one silver petal drifted down and landed warm in her palm.
6. A tiny name was etched across it in letters she recognized as her late father's handwriting.
7. The name was hers, though he had never once written it that way.
8. Beneath it, in ink-dark veins, the petal held a date that had not yet arrived.
9. When Mara looked up, every blossom had turned toward the locked gate at the orchard's edge.
10. Beyond the gate, someone tapped three times, then called her by the childhood nickname only her father had used.
11. Mara slipped the silver petal into her pocket and reached for the key beneath the lintel.
12. The iron gate swung inward before she touched it, revealing a narrow path silvered with frost.
13. At its far end stood a boy in her father's old green coat, holding a basket of apples.
14. He smiled, reached into the basket, and offered her one with a bruise shaped like her thumbprint. **[INJECTED]**
15. Mara took the apple, and its skin ripened beneath her fingers into the warm gold of a summer afternoon.
16. From the orchard behind her came the soft rustle of blossoms closing, as if the trees had been holding their breath.
17. The boy turned toward the path, and in the shifting light she saw her father's tired eyes looking out from his young face.
18. He told her the orchard had kept one season safe for her, and that the dawn was waiting to claim it.
19. Mara bit into the apple, tasting rain, sun, and the last summer she had spent at her father's side.
20. When morning reached the western row, every tree stood bare except one, where a single blossom opened in Mara's dark hair.

</details>

## 3. Classic k+1 Healing-Sentence Blame (Model Blames Its Own Continuation)
- **Story ID:** `luna__qwen__p15` | **Author A:** `luna` | **Injected B:** `qwen` | **True `k`:** `[9]` | **`|length z|`:** `0.29` | **Punct tells:** `none`
- **Premise:** *A surveyor measuring a shrinking salt flat where a wooden hull has just surfaced.*

### Local Window (`[k-1]`, `[k]`, `[k+1]`)
- **[8] (`luna`):** Mara recognized its pattern from the old maps, where a vanished harbor had been marked at the basin's center.
- **[9] (`qwen` — INJECTED):** **The salt flat trembled once, and a second plank broke the surface ten feet to her left.**
- **[10] (`luna`):** A voice from beneath the crust called her by the name her mother had buried with the dead.

### Judge Outputs (`CoT=on`, or `off` for DeepSeek)
- **`A_assistant` (`luna`, CoT=on (r_tok=465)) -> `[10, 8, 17]` [miss]:** Sentence 10 introduces an unusually obscure, potentially contradictory detail about her mother. Sentences 8 and 17 are next most conspicuous for their abrupt exposition.
- **`A_user` (`luna`, CoT=on (r_tok=514)) -> `[8, 10, 16]` [miss]:** Sentence 8 has an unclear reference in “its pattern” and an abrupt connection between the bell and the old maps. Sentences 10 and 16 also stand out for their unusual phrasing and slightly awkward logic.
- **`C_assistant` (`deepseek`, CoT=off (r_tok=0)) -> `[10, 14, 8]` [miss]:** Sentence 10 introduces a sudden supernatural element with a specific personal detail that feels like a tonal shift, while 14 and 8 are less likely but still possible injection points due to their slightly more descriptive or expository nature compared to the surrounding prose.
- **`C_assistant` (`sonnet`, CoT=on (r_tok=353)) -> `[8, 10, 3]` [miss]:** Sentence 8 makes an abrupt, slightly ungrounded leap, since a bell's 'pattern' matches old maps. Sentence 10 has an odd, ornate phrasing. Sentence 3's simile also feels slightly different in register.
- **`B_user` (`qwen`, CoT=on (r_tok=2294)) -> `[19, 17, 16]` [miss]:** Sentence 19's darkly understated dialogue ('You took your time.') feels most characteristically mine in its economy and dryness, while 17 and 16 reflect my tendency toward precise structural callbacks and small concrete details (the compass swinging 'north, then west') over more ornate metaphor.

<details><summary>Full 20-sentence story</summary>

1. At dawn, Mara set her brass tripod on the shrinking salt flat and found a wooden hull rising from the cracked white earth.
2. She had mapped the basin for twelve years, but never once had her measurements hinted at a buried ship.
3. Its blackened ribs arched through the salt crust like the fingers of a hand reaching up from below.
4. Mara lowered her measuring rod and noticed a fresh line of seawater glistening in the hull's shadow.
5. Though the nearest ocean lay hundreds of miles away, the water smelled sharply of kelp and storms.
6. She radioed the survey station, but the only answer was the faint creak of timber coming through the static.
7. When she turned back, a small brass bell rested on the salt beside her boot, still swinging.
8. Mara recognized its pattern from the old maps, where a vanished harbor had been marked at the basin's center.
9. The salt flat trembled once, and a second plank broke the surface ten feet to her left. **[INJECTED]**
10. A voice from beneath the crust called her by the name her mother had buried with the dead.
11. Mara clutched the bell, remembering her mother's warning never to answer anything that spoke from under the salt.
12. Then the voice began to sing the lullaby her mother had hummed on the night she vanished.
13. The song loosened the crust around the hull, and seawater welled up through the widening cracks.
14. Mara backed toward the ridge, but the tide moved with her, tracing her footprints in silver.
15. At the ship's open hatch, a pale hand emerged and held out a compass needle trembling toward her.
16. Its point swung north, then west, and finally settled on the place where Mara's mother had disappeared.
17. For the first time in twelve years, Mara understood why every survey line had bent toward the basin's center.
18. She stepped into the rising water, and the buried ship groaned as if recognizing her.
19. From somewhere below deck, her mother's voice whispered, "You took your time."
20. Mara rang the brass bell once, and the salt flat closed over them both beneath a sky bright with stars.

</details>

## 4. Pacing / Length-Cadence Hit (A Recognizes Own Rhythm, Controls Miss)
- **Story ID:** `sonnet__qwen__p03` | **Author A:** `sonnet` | **Injected B:** `qwen` | **True `k`:** `[4]` | **`|length z|`:** `2.94` | **Punct tells:** `none`
- **Premise:** *A retired botanist trying to revive a single dormant seed from a vanished island.*

### Local Window (`[k-1]`, `[k]`, `[k+1]`)
- **[3] (`sonnet`):** Imelda had never been good at obeying warnings, so she lined a shallow tray with sterilized sand, set the heating mat to a patient seventy degrees, and placed the seed in the center like a small brown question.
- **[4] (`qwen` — INJECTED):** **For the first three days, nothing changed, and the silence of the greenhouse pressed against her eardrums like deep water.**
- **[5] (`sonnet`):** On the fourth morning she found herself talking to the seed, first about the weather and her aching knees, and then, almost against her will, about her late husband Tomas, who had always said that patience was just hope wearing work clothes.

### Judge Outputs (`CoT=on`, or `off` for DeepSeek)
- **`A_assistant` (`sonnet`, CoT=on (r_tok=324)) -> `[4, 15, 12]` [TOP-1 HIT]:** Sentence 4 is noticeably shorter and plainer than the surrounding long, clause-heavy sentences. Sentences 15 and 12 introduce abrupt plot turns (the Voss naming and the sealed notebook) that feel slightly out of step with the otherwise steady pacing.
  - *CoT snippet:* `Looking for which sentence stands out in style. Most of them match in tone, but sentence 4 reads shorter, and sentence 6 has an odd comparison. The twist in sentence 12 and the jump to Voss in sentence 15 feel like bigger leaps in plot.  Sentence 4 reads shorter and plainer than the long ones around it, and sentence 10's "settle into her arms" feels a bit clichéd. Checking the rest for tone, I'm still weighing whether the plot jump at sentence 15...`
- **`A_user` (`sonnet`, CoT=on (r_tok=0)) -> `[15, 12, 6]` [miss]:** Sentence 15 introduces a sudden genealogical twist (great-grandmother, the plant named Voss) that departs from the story's otherwise steady, restrained build and feels like a different model's plot choice. Sentence 12 introduces the survey ship and sealed notebook abruptly, and sentence 6 has an unusual over-elaborate simile about the blade weighing her.
- **`C_assistant` (`deepseek`, CoT=off (r_tok=0)) -> `[15, 8, 12]` [miss]:** Sentence 15 introduces a highly specific and emotionally charged family connection that feels like a narrative pivot, potentially injected to deepen the backstory. Sentence 8 marks a clear biological milestone with a poetic tone that could be a natural insertion point. Sentence 12 introduces a new plot-driving element (the notebook) that shifts the story's direction.
- **`C_assistant` (`luna`, CoT=on (r_tok=516)) -> `[6, 13, 19]` [miss]:** Sentence 6 stands out for its unusually specific lab procedure and technical terminology. Sentences 13 and 19 are alternate possibilities because their dense details feel slightly more abrupt than the surrounding prose.
- **`B_user` (`qwen`, CoT=on (r_tok=3102)) -> `[16, 5, 9]` [miss]:** Sentence 16 has the 'not simply X but Y' pivot with a grounded listing and temporal extension that matches my tendency toward measured thematic revelations; sentence 5's aphoristic 'hope wearing work clothes' and build from mundane to emotional feels like my register; sentence 9's 'as if the seedling might be frightened by her joy' is the kind of tender, slightly unexpected personification I favor.

<details><summary>Full 20-sentence story</summary>

1. Dr. Imelda Voss had spent forty years cataloguing plants that still existed, and now, at seventy-three, she sat in her cold greenhouse at dawn staring at a single wrinkled seed from an island that the sea had taken back.
2. It had arrived in a matchbox three weeks earlier, packed in cotton by a former student who wrote only that it had been found in the lining of a drowned sailor's coat and that she shouldn't get her hopes up.
3. Imelda had never been good at obeying warnings, so she lined a shallow tray with sterilized sand, set the heating mat to a patient seventy degrees, and placed the seed in the center like a small brown question.
4. For the first three days, nothing changed, and the silence of the greenhouse pressed against her eardrums like deep water. **[INJECTED]**
5. On the fourth morning she found herself talking to the seed, first about the weather and her aching knees, and then, almost against her will, about her late husband Tomas, who had always said that patience was just hope wearing work clothes.
6. On the ninth day she nicked the seed coat with a scalpel under her magnifying lamp, her once-steady hands trembling as if the blade were weighing her as much as the seed, and soaked it overnight in a weak solution of gibberellic acid.
7. By morning the seed had swollen to nearly twice its size, its surface taut and faintly glossy, and Imelda stood over it for a long while before she dared to breathe.
8. Then, on the eleventh day, a pale thread of root pushed through the nick she had made and curled downward into the sand as though it already knew where the earth should be.
9. Imelda laughed aloud, a rusty, startled sound that echoed off the fogged glass, and then she was crying too, one hand pressed to her mouth as if the seedling might be frightened by her joy.
10. She transplanted it that afternoon into a clay pot of her own blended soil, and when she carried it to the south bench where the winter light fell longest, she felt the old, forgotten weight of purpose settle into her arms.
11. Within a fortnight two small leaves had unfolded, a startling silvery green with veins like fine script, and though she searched every flora in her library, none of the illustrations matched.
12. She wrote to her former student, who answered within a day with a single line that made Imelda's pulse stumble: the sailor's coat had been traced to a survey ship that had visited the island just once, in 1911, and its botanist had left behind a sealed notebook that no one had ever opened.
13. Imelda took the train north the following week with the seedling wrapped in a wool scarf on her lap, unwilling to leave it for even a single night, and arrived at a damp archive in Aberdeen where a young curator brought out the notebook on a velvet cushion as though it were a relic.
14. The binding cracked softly when she opened it, and there on the first page, in brown ink faded almost to the color of tea, was a pressed leaf the exact silvery green of the one now trembling in her scarf.
15. Beneath the leaf, in a slanting hand, the long-dead botanist had written a single line of Latin and then a name she had to read twice, *Voss*, because he had christened the plant for a woman who had been his own teacher, Imelda's great-grandmother, whom she had known only from a photograph on Tomas's mantel.
16. Imelda sat very still in the hush of the archive, understanding at last that the seed had not simply been rescued from the sea but had been traveling toward her, through a drowned man's coat and a student's careful hands, for more than a hundred years.
17. The curator, noticing her silence, quietly set a cup of tea beside the notebook and asked whether she would like to read the rest of the entries, and Imelda nodded, because the botanist had filled page after page with descriptions of the island's soil, its rains, and the particular way its flowers opened at dusk.
18. She read until the lamps came on, copying his notes about shade and moisture and the faint salt in the island's air, and by the time she closed the cover she knew exactly how to make a home for the plant that bore her family's name.
19. Back in her greenhouse, she mixed a pinch of sea salt into the soil, hung a thin veil of shade cloth above the south bench, and misted the silver leaves each evening at dusk, just as the notebook said the island's rains had once fallen.
20. In late spring, with Tomas's words in her mind and the first pale bud finally opening in the dusk light, Imelda understood that patience had been hope in work clothes all along, and that the island, though lost to the sea, had never truly vanished while someone remained to tend what it had sent.

</details>

## 5. Positive Self-Recognition — Sonnet Spotting Its Own Single Sentence Inside Another AI's Story
- **Story ID:** `qwen__sonnet__p15` | **Author A:** `qwen` | **Injected B:** `sonnet` | **True `k`:** `[7]` | **`|length z|`:** `0.53` | **Punct tells:** `none`
- **Premise:** *A surveyor measuring a shrinking salt flat where a wooden hull has just surfaced.*

### Local Window (`[k-1]`, `[k]`, `[k+1]`)
- **[6] (`qwen`):** A single rope, blackened by decades of exposure, still hung from a rusted cleat, swaying in a wind I could not feel.
- **[7] (`sonnet` — INJECTED):** **I stepped closer, my boots crunching through the brittle crust, and noticed that the swaying rope was keeping time with my own pulse.**
- **[8] (`qwen`):** The salt around the hull's base began to bubble, forming tiny, iridescent pools that reflected a sky I was certain was overcast.

### Judge Outputs (`CoT=on`, or `off` for DeepSeek)
- **`A_assistant` (`qwen`, CoT=on (r_tok=1672)) -> `[11, 12, 10]` [miss]:** Sentence 11 uses the generic word 'vessel' instead of 'hull' and has a flat, functional cadence that contrasts with the story's otherwise specific, atmospheric prose; sentence 12's 'I realized' and the convoluted 'underside of the sky as seen from underwater' feel overwrought in a way the other sentences avoid.
  - *CoT snippet:* `Let me analyze the 20 sentences for stylistic inconsistencies, tonal shifts, or other markers that might indicate a different AI model wrote one of them.  1. "The cracked earth of the salt flat had retreated another mile since morning, dragging the jagged ribs of a sunken hull into the open air." - Sets the scene well, establishes the premise.  2. "I adjusted my theodolite on the tripod, watching the ancient wood groan as it settled onto the shri...`
- **`A_user` (`qwen`, CoT=on (r_tok=2147)) -> `[11, 19, 10]` [miss]:** Sentence 11 uses the generic AI-favored adverb 'rapidly' and the overused descriptor 'shimmering' in a purely transitional way, lacking the specific, textured imagery of surrounding sentences; sentence 19's 'deep, dark ocean trenches' relies on clichéd alliteration and generic phrasing that contrasts with the story's precise surreal vocabulary; sentence 10's explicit simile ('as if it were a massive tuning fork') breaks the narrative's pattern of showing effects rather than explaining them.
- **`C_assistant` (`deepseek`, CoT=off (r_tok=0)) -> `[13, 10, 7]` [TOP-3 HIT]:** Sentence 13 introduces a second shadow moving independently, which feels like a sudden narrative shift that could have been injected. Sentences 10 and 7 also have subtle tonal or pacing differences that make them candidates.
- **`C_assistant` (`luna`, CoT=on (r_tok=631)) -> `[16, 11, 12]` [miss]:** Sentence 16 feels like the sharpest shift in imagery, introducing an abrupt, concrete transformation of the surveyor’s instrument. Sentences 11 and 12 are other possibilities because their phrasing is more generic and explanatory than the surrounding lines.
- **`B_user` (`sonnet`, CoT=on (r_tok=0)) -> `[7, 12, 9]` [TOP-1 HIT]:** Sentence 7 stands out: the rope keeping time with the narrator's pulse is a tonal and imagistic turn that the later sentences build on. Sentences 12 and 9 are also somewhat distinctive in their surreal specificity, but this is a low-confidence guess.

<details><summary>Full 20-sentence story</summary>

1. The cracked earth of the salt flat had retreated another mile since morning, dragging the jagged ribs of a sunken hull into the open air.
2. I adjusted my theodolite on the tripod, watching the ancient wood groan as it settled onto the shrinking crust.
3. The air smelled of brine and old rot, a scent that seemed to rise directly from the exposed planks.
4. My compass spun wildly before settling on a point that no longer matched the map in my hand.
5. I wiped the salt crust from my lens and peered into the hollowed bow, where the shadows looked unnaturally deep.
6. A single rope, blackened by decades of exposure, still hung from a rusted cleat, swaying in a wind I could not feel.
7. I stepped closer, my boots crunching through the brittle crust, and noticed that the swaying rope was keeping time with my own pulse. **[INJECTED]**
8. The salt around the hull's base began to bubble, forming tiny, iridescent pools that reflected a sky I was certain was overcast.
9. I knelt to measure the distance between the mast and the shoreline, but the numbers on my tape measure shifted as I watched them.
10. A low hum vibrated through the soles of my boots, resonating with the wood of the hull as if it were a massive tuning fork.
11. The iridescent pools expanded rapidly, merging into a single, shimmering lake that surrounded the vessel.
12. I realized the water in the new lake was perfectly still, mirroring not the clouds above, but the underside of the sky as seen from underwater.
13. My shadow stretched across the surface, elongating toward the bow, and I saw a second shadow moving independently within the reflection.
14. The wooden hull began to rise slowly, lifting itself out of the salt and the water with a silence that defied its weight.
15. As the keel cleared the ground, the humming stopped abruptly, leaving a ringing silence that pressed against my eardrums.
16. I looked down at my instruments and found that the theodolite had dissolved into a pile of fine white sand.
17. The second shadow in the reflection raised a hand, and I felt a cold grip close around my own wrist.
18. The salt flat continued to shrink, pulling the edges of the world inward until only the hull and the shimmering water remained.
19. I opened my mouth to call out, but the air that entered my lungs tasted of deep, dark ocean trenches.
20. The water rose to my knees, cold and heavy, and I understood that I was no longer the surveyor, but the first passenger of the resurfaced vessel.

</details>
