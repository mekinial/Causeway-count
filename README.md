# Causeway Count

Counts the vehicles on LTA's Woodlands and Tuas checkpoint traffic cameras, in both directions
(Singapore → Johor Bahru and Johor Bahru → Singapore), every 5 minutes (as often as LTA posts new photos), and compares each count
with what is usual for that half hour of the week. Runs for free on GitHub Actions and GitHub Pages.

**Website:** `https://<your-github-name>.github.io/causeway-count/` (once Pages is on, see below)

## Setup (once)

1. **Make the repository public:** Settings → General → Danger Zone → Change visibility → Public.
   GitHub only gives free unlimited Actions minutes and free Pages hosting to public repositories.
   Nothing private is in here: only public traffic data and code.
2. **Turn on the website:** Settings → Pages → Build and deployment → Source: *Deploy from a branch*,
   Branch: `main`, folder: `/docs` → Save. The link appears at the top of that page after a minute.
3. **Start counting:** Actions tab → if asked, click *I understand my workflows, go ahead and enable them*.
   Then open *Count vehicles* → *Run workflow* once. After that it keeps itself going: each run counts every 5 minutes for about 5.5 hours and then starts the next
   run (GitHub's own timer never fired for this repository; an hourly back-up schedule restarts the relay if it stops).
4. **Fill in past weeks (optional, recommended):** Actions → *Fill in past weeks* → *Run workflow*
   (default 28 days, takes 2-3 hours). Then "busier / quieter than usual" works straight away.
5. On your phone, open the website and use *Add to Home Screen*: it opens full-screen like an app.

Optional: a free [data.gov.sg](https://data.gov.sg) API key, saved as a repository secret named
`DATA_GOV_SG_API_KEY` (Settings → Secrets and variables → Actions), if the feed ever starts refusing requests.

GitHub pauses scheduled runs in a repository with no activity for 60 days. The counter commits its counts,
which normally counts as activity; if it ever pauses, re-enable it in the Actions tab.

## How it works

- `counter/count.py` downloads the latest photos from the
  [data.gov.sg Traffic Images API](https://data.gov.sg/datasets/354/view) (cameras 2701, 2702, 4703, 4713),
  counts vehicles inside the lane outlines in `counter/cameras.json` in three groups (cars and vans; heavy vehicles
  and buses; motorbikes), and writes `docs/data/`:
  `latest.json` (current counts, boxes for the photo overlay), `history/YYYY-MM.csv` (every count),
  `usual.json` (median per half hour of the week over 8 weeks) and `recent.json` (last 36 hours).
- Vehicle detection (`counter/detect.py`) runs a small ONNX model on tiles of each photo, plus a crowd-counting model for motorbike queues:
  - `models/vehicles-visdrone-yolo11s.onnx`: cars, vans, buses, lorries. YOLO11s trained on VisDrone
    (dense, small traffic seen from above) by EdgeFirst / Au-Zone Technologies,
    [huggingface.co/EdgeFirst/visdrone-yolo11-det](https://huggingface.co/EdgeFirst/visdrone-yolo11-det), AGPL-3.0.
  - `models/crowd-dmcount.onnx`: the motorbike-queue signal. DM-Count crowd counting (NeurIPS 2020,
    [cvlab-stonybrook/DM-Count](https://github.com/cvlab-stonybrook/DM-Count), UCF-QNRF weights, MIT), ONNX from
    [mlboydaisuke/DM-Count-Crowd-OpenVINO](https://huggingface.co/mlboydaisuke/DM-Count-Crowd-OpenVINO)
    (sha256 3e5a6c65…96197). Packed bike queues look like a crowd of riders' heads; the reading is shown as a
    level (Light / Moderate / Heavy / Packed against its own last 8 weeks), never as a count.
- Directions per lane were set from each camera's position, headlights vs tail-lights in night photos, and
  left-hand traffic. The website draws the outlines on the photo so they can be checked.
- `docs/index.html` is the website (plain HTML, no build step). Live photos load straight from data.gov.sg.

Run locally: `pip install -r requirements.txt`, then `python counter/count.py` (count now),
`python counter/count.py --at 2026-12-03T07:00 --dry` (test a past time).

## Limits

- Each number is vehicles **in view** at that moment, not vehicles per hour.
- The headline minutes: to Johor, LTA's live traffic time for the last expressway stretch to the checkpoint (booth
  queue not included); into Singapore, an **estimate** from the queue in view at guessed clearing rates
  (`estimate_per_min` in `counter/cameras.json`). The cameras see only the last few hundred metres, so estimates read
  low in big jams; "+" marks a count in the busiest tenth of the last 8 weeks (queue probably past the camera).
- Motorbikes are shown as a queue level, not a count: packed bike queues can't be counted bike by bike. The level reads
  low at dawn and night. Night and heavy rain lower all counts.
- Only vehicles still waiting to clear a checkpoint are counted (arrivals on the BKE and AYE are left out).
  Most mornings (Mon-Sat about 5:30-10am) one Second Link road is reversed towards Singapore; `contraflow` in
  `counter/cameras.json` sets that window.
- Malaysia's official highway cameras sit behind a reCAPTCHA, so the Johor side is not counted.

## Credits and licence

Contains information from Traffic Images accessed from data.gov.sg, which is made available under the
terms of the [Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
Independent personal project, not affiliated with LTA or any government agency.

Code: AGPL-3.0 (same as the models it uses), see `LICENSE`.
