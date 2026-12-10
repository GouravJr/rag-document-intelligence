# 🎯 Job Application Tracker

A personal job application tracker built for AI/ML, Data Science, and Data Engineering roles in Germany. Scraped 52 live listings across **LinkedIn, StepStone, Indeed, and Xing** using [Apify](https://apify.com), then scored each against my resume.

![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)
![Apify](https://img.shields.io/badge/Apify-Scraping-00C48C?logo=apify&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Features

- **52 curated jobs** — Werkstudent and internship roles scraped from 4 German job platforms
- **Resume match scoring** — Each job rated 6–10 based on skills alignment
- **Interactive checkboxes** — Track which jobs you've applied to
- **Personal notes** — Add interview dates, contacts, and status updates per job
- **Persistent storage** — Progress saves across browser sessions
- **Filter & sort** — By status (applied/pending), platform source, score, location, or company
- **Search** — Full-text search across titles, companies, locations, and match reasons
- **Direct apply links** — One click opens the job listing on the original platform

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18 (hooks, functional components) |
| Styling | Inline CSS-in-JS, system fonts |
| Storage | Browser-based persistent storage API |
| Data source | Apify actors for LinkedIn, StepStone, Indeed, Xing |

## Data Sources

Jobs were scraped using the following Apify actors:

| Platform | Actor | Jobs Found |
|----------|-------|-----------|
| LinkedIn | `curious_coder/linkedin-jobs-scraper` | 30 |
| StepStone | `memo23/stepstone-search-cheerio-ppr` | 100 |
| Indeed | `valig/indeed-jobs-scraper` | 4 |
| Xing | `shahidirfan/Xing-Jobs-Scraper` | 100 |

After deduplication and relevance filtering, **52 jobs** made it into the tracker.

## Match Scoring

Each job is scored against the resume on a 1–10 scale:

| Score | Tier | Criteria |
|-------|------|----------|
| 9–10 | 🟢 TOP MATCH | Direct skill overlap (Python, ML, PyTorch, Docker), role title match, English-friendly |
| 8 | 🔵 STRONG | Strong partial match (data analytics, BI, SQL), recognizable brand |
| 7 | 🟣 GOOD | Relevant domain with transferable skills |
| 6 | ⚪ DECENT | Adjacent role, weaker overlap but worth applying |

## Search Queries Used

```
LinkedIn:  AI ML engineer intern, data analyst werkstudent, data engineer intern,
           machine learning werkstudent, data scientist intern werkstudent
           (all filtered: Germany, past 24 hours)

Indeed:    "data analyst intern" + "machine learning werkstudent"
           (country: DE, past 3 days)

StepStone: data-analyst-werkstudent, machine-learning-intern, ai-engineer-werkstudent
           (all: /in-deutschland)

Xing:      "Data Analyst Werkstudent", "Machine Learning Werkstudent",
           "AI Engineer Praktikum", "Data Science Intern Germany"
```

## Getting Started

### Option 1: Use as a Claude Artifact

The `job_tracker.jsx` file is designed to run as a React artifact in Claude.ai. Simply paste the code into a new artifact.

### Option 2: Run locally with Vite

```bash
# Create a new React project
npm create vite@latest job-tracker -- --template react
cd job-tracker

# Replace src/App.jsx with job_tracker.jsx content
cp path/to/job_tracker.jsx src/App.jsx

# Install and run
npm install
npm run dev
```

> **Note:** The persistent storage API (`window.storage`) is specific to the Claude artifact environment. For local use, replace it with `localStorage`:
>
> ```js
> // Replace window.storage.get(key) with:
> JSON.parse(localStorage.getItem(key))
>
> // Replace window.storage.set(key, value) with:
> localStorage.setItem(key, JSON.stringify(value))
> ```

## Project Structure

```
job-tracker/
├── job_tracker.jsx    # Main React component (all-in-one)
└── README.md          # This file
```

## Customizing for Your Own Job Search

1. **Edit the `JOBS` array** — Replace with your own scraped jobs
2. **Update scoring** — Adjust `tierOf()` thresholds to match your criteria
3. **Add platforms** — Add new entries to `SRC_COLORS` for additional sources
4. **Re-scrape** — Use the Apify actors listed above with your own search queries

## Resume Context

This tracker was built for the following profile:

- **Degree:** M.Sc. Artificial Intelligence Engineering, Universität Passau
- **Experience:** Data Analyst Intern @ IBM, Full Stack Developer Intern @ Kissflow
- **Skills:** Python, PyTorch, TensorFlow, Scikit-learn, SQL, Power BI, Docker, React
- **Target:** Werkstudent / Internship in AI/ML, Data Science, Data Engineering in Germany

## License

MIT — feel free to fork and adapt for your own job search.

---

Built with Claude + Apify · [gourav.srinivasalu@gmail.com](mailto:gourav.srinivasalu@gmail.com) · [LinkedIn](https://linkedin.com/in/gourav-srinivasalu) · [GitHub](https://github.com/GouravJr)
