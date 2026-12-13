# Live demo script (about 6 minutes)

Fits after slide 10 ("AI can help us answer the classic public health questions"), or in place of
slides 7-8. Open the site once beforehand so it is warm, and have the offline laptop copy running
(`python app.py`) as a backup. Zoom the browser to 110-125% for the room.

**0:00 · Overview (30 s).** "This is the Zamboanga Peninsula, all 71 LGUs. Everything you will see is
synthetic data, so we can play safely, but the boundaries are real. Five questions, five workspaces."
Switch the map dropdown to *Dengue early-warning status*.

**0:30 · Discover (60 s).** "Before any analysis, clean the data." Point to *Fix before use*: 34
duplicates and impossible values, each with a reason. Click *Flagged only* on the map. "Nothing is
deleted automatically. A person fixes it at source. That is the lesson from the PhilHealth pilot:
clean data first."

**1:30 · Assess (75 s).** "Notified TB is not the same as actual TB." Show the map of missed cases,
click a dark LGU, read the range out loud. "It is an estimate with a range, not a count." Move the
*target detection* slider from 80% to 90%: "this many more people found and treated a year, and this
many of them in GIDAs." Point at *What drives the estimate*: "poverty and malnutrition, not magic."

**2:45 · Anticipate (75 s).** Show the red LGUs. The chart opens on the largest current outbreak:
"Black is what happened. The coloured bands are what is normal for that week in this LGU. Blue dashes
are the next four weeks, with a range." Point to *How good is the forecast?*: "We test it honestly,
against simply assuming next week looks like this week."

**4:00 · Prioritize (75 s).** "Now the hard part: where do we send ten teams?" Drag *Dengue outlook*
up to 50 and watch the stars move. Set the equity floor to *off*, then switch *Send teams in order of*
to *Population size*: the stars jump to the cities and *Teams to GIDAs* falls. Switch to *Missed TB
cases (raw count)*: more cases covered, fewer GIDAs. "Counts find more cases; need per person reaches
the most underserved. That is a policy choice, and it belongs to you, not to the algorithm." Put the
floor back to 30% and show it protects GIDAs whichever order you pick.

**5:15 · Integrity (45 s).** "Finally, trust." Pick a pair in the review queue: "Same person or not?"
Ask the room, then click their answer. "AI did the 1,500 records. People decide the 32 hard cases.
AI flags; people decide."

**6:00 · Close.** "None of this needs new data collection. It needs connected data, clear guardrails,
and a person accountable for each decision."

## If someone asks
* *Is this real data?* No. It is synthetic, shaped like real tables, so nobody's records are exposed.
* *How accurate is it?* Each page shows its own validation, and every estimate has a range.
* *Could we do this with our data?* The data layer swaps to real tables in Azure without changing the app.
* *Why does the forecast dip in week 4?* That week falls in early January. The model learned the
  usual post-holiday drop from past years, and its range widens to show the uncertainty.
