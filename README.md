# TerraScan

**Fast Detection of Aircraft, Vehicles, and Ships from Satellite Imagery**
B.Tech ECM · Semester VII (4-1) Project · Mahindra University · December 2026

TerraScan finds and counts **aircraft**, **cars** and **ships** in satellite and aerial images using YOLO26 models trained
on DOTA v1.0. One link opens a home page where you choose a category; each category opens its full website.

| Category | Status | What the website does |
|---|---|---|
| ✈️ Aircraft | Completed | Upload a satellite image or a camera photo (auto-detected), choice of six trained models, annotated image and CSV, **map of 917 US airports** (draw a box and count) |
| 🚗 Cars | Partially implemented | Satellite / drone / coarse image types, parking occupancy, one-click examples, choice of models and engines (PyTorch / Core ML), compare all models |
| 🚢 Ships | Partially implemented | Ship lengths in metres, large ships and small boats, long-ship half-size pass, **ports map of 60 world ports (12 in India)** |

Every website shows the error measured on held-out test scenes and keeps the confidence threshold under
*Advanced*, set to the value chosen on validation scenes.

## Run it

Needs macOS or Linux, Python 3.11+, and [Git LFS](https://git-lfs.com) (the trained models are stored with LFS).

```bash
git clone https://github.com/tanishajamiwork-cell/TerraScan.git
cd TerraScan
./setup.sh        # one time: creates a Python environment for each app and installs requirements
./start.sh        # starts all three apps and the home page
```

Then open **http://127.0.0.1:8100** and choose Aircraft, Cars or Ships. Press Ctrl+C to stop.
The maps need an internet connection (they download aerial imagery: USGS National Map for airports, Esri for ports).

## Repository layout

```
hub/        home page with the category picker; forwards /aircraft, /cars, /ships to the three apps
aircraft/   aircraft project – code (src/), configs, tests, results, trained models (runs/*/weights/best.pt)
cars/       car project – same layout, plus Core ML exports used by the website
ships/      ship project – same layout, plus the ship verifier
setup.sh    one-time setup          start.sh   start everything
```

Each project folder has its own README with training, evaluation and testing commands.
The DOTA images, Kaggle notebooks' outputs and raw training caches are not included (too large); see each project's
README for how to download and prepare the data.

## Results (held-out DOTA test scenes)

| | Best model | F1 | Count error per scene |
|---|---|---|---|
| Aircraft (70 scenes, 2,531 aircraft) | P2 – YOLO26s-OBB + small-object layer | 0.951 | 2.80 |
| Cars (165 scenes, 5,438 cars) | M1 – YOLO26m-OBB | 0.726 | 17.1 |
| Ships (108 scenes, 8,960 ships) | B1 + half-size pass | 0.934 | 6.75 (total within 1.8%) |

## Team

| Name | Roll no. |
|---|---|
| Sai Tanisha Jami | SE23UECM024 |
| Shivakaran Reddy Gantla | SE23UCSE063 |
| Purnitha Nagalla | SE23UECM038 |

Guide: Prof. J. L. Bhattacharya, Department of Electrical & Computer Engineering, Mahindra University.

Models were trained on DOTA v1.0 (expert-labelled). Sample images come from DOTA, COWC, CARPK and PUCPR+ test sets
and are included for academic demonstration only.
