# RouteX — Smart Pizza Delivery Time Planner

A Flask + Python version of RouteX that keeps the original multi-page website layout and styling direction while moving order storage and optimization into Python.

## Run locally
```bash
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Deploy
Push this folder to GitHub. It can be deployed on a Python-capable host such as Render using the included `requirements.txt` and `Procfile`.

## Included
- Original RouteX HTML structure, with a matching dark premium CSS theme
- Flask API + SQLite order persistence
- UCS and A* pathfinding
- Hill Climbing and Genetic Algorithm route ordering
- Random Forest delivery-time prediction endpoint
- Interactive orders, dashboard, schematic map, and Algorithm Lab

## Academic / data note
The road graph and initial order rows are illustrative sample data. The Random Forest is trained on generated demo records; replace these with measured delivery data before making real-world accuracy claims. UCS/A* calculate paths between graph nodes; Hill Climbing/Genetic Algorithm optimize the order of multiple delivery stops.
