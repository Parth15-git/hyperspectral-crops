# Decisions made while you were away

| Date | Decision | Reason |
|---|---|---|
| 23 Dec 2026 | Test flight normalisation further before building anything on it | It is the only thing that rescued new-season prediction, and it was found after seeing the failure |
| 23 Dec 2026 | First stress-test it with uneven plot mixes on data already here | Costs nothing; its main weak point is that all three seasons share the same fertiliser mix |
| 23 Dec 2026 | Then look for independent data, small and account-free | One trial cannot show that a method generalises |
| 23 Dec 2026 | Chose gap 1 in GAPS.md (does flight normalisation only work because the plot mix matches, and do reference plots fix it?) | Open data for two sensors, runs on a CPU, matters to a real farm where one field has one fertiliser rate, and a negative result is still useful |
| 23 Dec 2026 | Hypotheses and pass marks fixed in docs/PREREG_transfer.md before running | Stops me tuning towards a win |
| 23 Dec 2026 | Published baseline = ridge and multi-index from the Mellor et al. code, on their data and split | Their paper text gives only a range (1.26-2.54 t/ha), so I re-run the models instead of quoting numbers |
| 23 Dec 2026 | Did not enter STAR.VISION | Registration closed on 13 Nov, and entering is yours to decide |
| 23 Dec 2026 | Reported H1, H2, H1b and H2b as not met, although 2 of 3 wheat seasons agree with them | The rule said all 3 seasons; loosening it afterwards would be cheating |
| 23 Dec 2026 | Stopped after two exploratory controls | One trial with three seasons cannot settle it, and more variations on the same data would be fishing |

## For the user
1. **STAR.VISION: registration closed on 13 Nov 2026, 21:00 UTC+8.** Round 2 ends 29 Jan 2027. The only possible route is to ask
   campaign@star.vision whether a late team is accepted. If yes you would need: 2-5 members, all students or researchers at an institution;
   Track 3; a PDF proposal and short abstract (the round 1 deliverables). README.md, docs/TRANSFER.md and both figures can feed the proposal.
   Nothing has been sent.
2. **Strongest next step, if you want to continue:** more seasons or real farm fields with measured nitrogen. The Mellor et al. authors
   (their trial data is on Zenodo) are the natural people to ask. That message is yours to send.
3. Published at your request: https://github.com/Parth15-git/hyperspectral-crops (public). Downloaded data is left out (see .gitignore).
