# Before You Leave — Do These 4 Things

Do them in order. Each one is concrete. None requires understanding the project.

---

## THING 1: Back up the whole Mac Mini project to Google Drive (30-60 min)

This backs up everything, including the 6.3GB of PDB files that cannot be regenerated easily.

On your Mac Mini:
1. Open Google Drive desktop app (or upload via drive.google.com)
2. Create a folder in Drive called: "Independent_Research_BACKUP_June2026"
3. Upload the ENTIRE /Users/irene/Downloads/Independent_Research folder into it
4. Wait for the upload to finish (6.7GB will take a while on wifi)
5. Confirm you can see the files in Drive from your browser

This is your disaster recovery. If anything happens to the Mac Mini, everything is here.

---

## THING 2: Upload the TRIP_READING_PACK to Google Drive (5 min)

This is what you actually use during your trip.

1. In Google Drive, create a folder called: "Tox-Eval Bench — Trip Reading"
2. Upload ONLY the files inside TRIP_READING_PACK/ (7 files, all .md text files)
3. Confirm you can open them from your phone or laptop browser

These files are plain text. They open in Google Docs automatically in Drive.
You can read them on any device, annotate them, add your own notes.

---

## THING 3: Collect your Colab notebooks into one place (20 min)

Your Google Colab history is saved in your Google Drive under "Colab Notebooks."

1. Go to colab.research.google.com
2. Click File → Open notebook → Google Drive tab
3. Look for any notebooks related to this project (ABodyBuilder3, antibody, tox, etc.)
4. For each one: File → Download → Download .ipynb
5. Upload those .ipynb files into your Drive backup folder from Thing 1
   (subfolder: "Independent_Research_BACKUP_June2026/colab_notebooks/")

You don't need to understand what's in them right now. Just collect them in one place.

---

## THING 4: Set up GitHub for the code (20 min, follow these steps exactly)

This makes the code accessible from your laptop and shareable.

On your Mac Mini, open Terminal and run these commands one at a time:

    cd /Users/irene/Downloads/Independent_Research

    # Create the .gitignore file to exclude the large PDB files
    cat > .gitignore << 'EOF'
    data/sabdab/pdb_files/
    data/predicted_structures/
    data/oas/
    data/gtex/
    __pycache__/
    *.pyc
    .DS_Store
    EOF

    # Initialize git
    git init
    git add .
    git commit -m "Initial commit: complete Tox-Eval Bench pipeline and results"

Then:
1. Go to github.com and create a new PRIVATE repository called "tox-eval-bench"
2. DO NOT initialize it with a README (you already have files)
3. GitHub will show you two commands like:
       git remote add origin https://github.com/YOUR_USERNAME/tox-eval-bench.git
       git push -u origin main
4. Run those two commands in Terminal
5. Go to github.com/YOUR_USERNAME/tox-eval-bench and confirm the files are there

---

## WHAT YOU DO NOT NEED TO DO BEFORE LEAVING

- You do NOT need to understand the code
- You do NOT need to rerun any experiments
- You do NOT need to set up anything on your laptop
- You do NOT need to install Python or any packages on your laptop

During your trip: Google Drive + a browser + a browser AI. That's it.

---

## WHERE EVERYTHING LIVES (final state)

    GOOGLE DRIVE
    ├── Independent_Research_BACKUP_June2026/   ← full backup, 6.7GB
    │   ├── all scripts, data, everything
    │   └── colab_notebooks/                    ← your Colab .ipynb files
    │
    └── Tox-Eval Bench — Trip Reading/          ← what you use on your trip
        ├── 00_START_HERE.md
        ├── 01_WHAT_IS_THE_PROJECT.md
        ├── 02_CONCEPTS_GLOSSARY.md  (to be created)
        ├── 03_THE_PIPELINE.md       (to be created)
        ├── 04_THE_RESULTS.md        (to be created)
        ├── 05_PAPERS_TO_READ.md
        ├── 06_VIDEOS_AND_RESOURCES.md
        └── 07_QUESTIONS_TO_ANSWER.md

    GITHUB (github.com/YOUR_USERNAME/tox-eval-bench)
    └── all code and small data files (no PDB files)
        ├── scripts/
        ├── data/tox_eval_bench/
        ├── PROJECT_MAP.md
        ├── TIMELINE.md
        └── WALKTHROUGH.ipynb

    YOUR LAPTOP (on the trip)
    └── just a browser — access everything via Drive and GitHub
        do not install anything, do not run any code
