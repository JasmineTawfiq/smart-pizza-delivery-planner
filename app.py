
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime
import sqlite3, math, heapq, random, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)
DB = Path(__file__).with_name("routex.db")

# Demonstration network. Edge weights represent illustrative travel minutes.
GRAPH = {
    "Restaurant":{"A":4,"B":7,"H":6,"N":5},
    "A":{"Restaurant":4,"B":3,"I":2,"J":4},
    "B":{"Restaurant":7,"A":3,"C":4,"J":3},
    "C":{"B":4,"D":3,"K":2},
    "D":{"C":3,"E":4,"K":3},
    "E":{"D":4,"F":2,"L":3},
    "F":{"E":2,"G":4,"L":3},
    "G":{"F":4,"H":3,"M":2},
    "H":{"G":3,"Restaurant":6,"I":2},
    "I":{"H":2,"A":2,"N":3},
    "J":{"A":4,"B":3,"K":2,"N":2},
    "K":{"C":2,"D":3,"J":2,"L":3},
    "L":{"E":3,"F":3,"K":3,"M":2},
    "M":{"G":2,"L":2,"N":3},
    "N":{"Restaurant":5,"I":3,"J":2,"M":3}
}
COORDS = {"Restaurant":(0,0),"A":(2,3),"B":(4,3),"C":(7,3),"D":(9,2),"E":(10,-1),"F":(8,-3),"G":(5,-4),"H":(2,-3),"I":(1,0),"J":(5,1),"K":(7,0),"L":(8,-2),"M":(5,-2),"N":(3,-1)}

def db():
    con=sqlite3.connect(DB)
    con.row_factory=sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS orders(
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer TEXT NOT NULL,
            time_of_day TEXT NOT NULL, traffic TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending', created_at TEXT NOT NULL)""")
        count=con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if count==0:
            sample=[("A","Morning","Low"),("C","Afternoon","Medium"),("F","Evening","High"),("J","Afternoon","Low")]
            for c,t,tr in sample:
                con.execute("INSERT INTO orders(customer,time_of_day,traffic,created_at) VALUES(?,?,?,?)",(c,t,tr,datetime.now().isoformat()))

def all_orders():
    with db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM orders ORDER BY id DESC").fetchall()]

def ucs(start, goal):
    pq=[(0,start,[start])]; best={start:0}; explored=[]
    while pq:
        cost,node,path=heapq.heappop(pq)
        if cost!=best.get(node): continue
        explored.append(node)
        if node==goal: return path,cost,explored
        for nxt,w in GRAPH[node].items():
            nc=cost+w
            if nc<best.get(nxt,float("inf")):
                best[nxt]=nc; heapq.heappush(pq,(nc,nxt,path+[nxt]))
    return [],float("inf"),explored

def astar(start, goal):
    def h(n):
        x,y=COORDS[n]; gx,gy=COORDS[goal]
        return math.hypot(gx-x,gy-y)
    pq=[(h(start),0,start,[start])]; best={start:0}; explored=[]
    while pq:
        _,cost,node,path=heapq.heappop(pq)
        if cost!=best.get(node): continue
        explored.append(node)
        if node==goal: return path,cost,explored
        for nxt,w in GRAPH[node].items():
            nc=cost+w
            if nc<best.get(nxt,float("inf")):
                best[nxt]=nc; heapq.heappush(pq,(nc+h(nxt),nc,nxt,path+[nxt]))
    return [],float("inf"),explored

def leg(a,b):
    return ucs(a,b)[1]

def route_cost(route):
    points=["Restaurant"]+route+["Restaurant"]
    return sum(leg(a,b) for a,b in zip(points,points[1:]))

def hill_climb(stops, iterations=160):
    if len(stops)<2: return stops,route_cost(stops),[route_cost(stops)]
    current=stops[:]; random.Random(7).shuffle(current)
    score=route_cost(current); history=[score]
    rng=random.Random(7)
    for _ in range(iterations):
        candidate=current[:]; i,j=rng.sample(range(len(candidate)),2); candidate[i],candidate[j]=candidate[j],candidate[i]
        value=route_cost(candidate)
        if value<score: current,score=candidate,value
        history.append(score)
    return current,score,history

def genetic(stops, generations=100, population_size=40):
    if len(stops)<2: return stops,route_cost(stops),[]
    rng=random.Random(19)
    pop=[rng.sample(stops,len(stops)) for _ in range(population_size)]
    history=[]
    for _ in range(generations):
        pop.sort(key=route_cost); history.append(route_cost(pop[0]))
        elite=pop[:max(2,population_size//4)]
        nxt=[x[:] for x in elite]
        while len(nxt)<population_size:
            p1,p2=rng.sample(elite,2); cut=rng.randint(1,len(stops)-1)
            child=p1[:cut]+[x for x in p2 if x not in p1[:cut]]
            if rng.random()<.25:
                i,j=rng.sample(range(len(child)),2); child[i],child[j]=child[j],child[i]
            nxt.append(child)
        pop=nxt
    best=min(pop,key=route_cost)
    return best,route_cost(best),history

# A small Random Forest model trained on generated example rows. Replace with real delivery history for production.
def train_eta_model():
    rng=np.random.default_rng(42); n=1000
    X=pd.DataFrame({
        "distance":rng.uniform(1,18,n),
        "traffic":rng.integers(1,4,n),
        "prep":rng.uniform(8,25,n),
        "weather":rng.integers(1,4,n),
        "hour":rng.integers(10,24,n)
    })
    y=7+X.distance*2.0+X.traffic*4+X.prep*.65+X.weather*2.5+np.where(X.hour.between(17,21),5,0)+rng.normal(0,2,n)
    model=RandomForestRegressor(n_estimators=100,max_depth=9,random_state=42)
    model.fit(X,y)
    return model
ETA_MODEL=train_eta_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.get("/api/orders")
def get_orders():
    return jsonify(all_orders())

@app.post("/api/orders")
def add_order():
    data=request.get_json(force=True)
    customer=str(data.get("customer","")).strip().upper()
    tod=data.get("time_of_day","Afternoon")
    traffic=data.get("traffic","Medium")
    if customer not in list("ABCDEFGHIJKLMN"): return jsonify(error="Choose a valid customer location A–N."),400
    if traffic not in ["Low","Medium","High"]: return jsonify(error="Invalid traffic level."),400
    with db() as con:
        cur=con.execute("INSERT INTO orders(customer,time_of_day,traffic,created_at) VALUES(?,?,?,?)",(customer,tod,traffic,datetime.now().isoformat()))
        oid=cur.lastrowid
    return jsonify(id=oid,customer=customer,time_of_day=tod,traffic=traffic,status="Pending")

@app.delete("/api/orders/<int:oid>")
def delete_order(oid):
    with db() as con: con.execute("DELETE FROM orders WHERE id=?",(oid,))
    return jsonify(ok=True)

@app.delete("/api/orders")
def clear_orders():
    with db() as con: con.execute("DELETE FROM orders")
    return jsonify(ok=True)

@app.post("/api/optimize")
def optimize():
    data=request.get_json(force=True); ids=data.get("ids",[])
    orders=all_orders()
    chosen=[o for o in orders if o["id"] in ids]
    stops=list(dict.fromkeys(o["customer"] for o in chosen))
    if not stops: return jsonify(error="Add at least one delivery stop first."),400
    method=data.get("algorithm","hill")
    started=time.perf_counter()
    if method=="ucs":
        # UCS route between restaurant and each requested customer, in selected order.
        route=["Restaurant"]; total=0; explored=[]
        for stop in stops:
            p,c,e=ucs(route[-1],stop); route.extend(p[1:]); total+=c; explored.extend(e)
        p,c,e=ucs(route[-1],"Restaurant"); route.extend(p[1:]); total+=c; explored.extend(e)
        best=stops; cost=total; history=[]
    elif method=="astar":
        route=["Restaurant"]; total=0; explored=[]
        for stop in stops:
            p,c,e=astar(route[-1],stop); route.extend(p[1:]); total+=c; explored.extend(e)
        p,c,e=astar(route[-1],"Restaurant"); route.extend(p[1:]); total+=c; explored.extend(e)
        best=stops; cost=total; history=[]
    elif method=="genetic":
        best,cost,history=genetic(stops); route=["Restaurant"]+best+["Restaurant"]; explored=[]
    else:
        best,cost,history=hill_climb(stops); route=["Restaurant"]+best+["Restaurant"]; explored=[]
    elapsed=(time.perf_counter()-started)*1000
    traffic_penalty=sum({"Low":0,"Medium":3,"High":7}[o["traffic"]] for o in chosen)
    # route costs are illustrative network minutes; add prep and traffic to produce an estimated total.
    prep=12+len(chosen)*2
    eta=round(cost+prep+traffic_penalty)
    return jsonify(algorithm=method,route=route,distance_km=round(cost*.42,1),route_cost_min=round(cost,1),eta_min=eta,execution_ms=round(elapsed,3),explored=explored,history=history,stops=len(stops))

@app.post("/api/predict")
def predict():
    d=request.get_json(force=True)
    x=pd.DataFrame([{"distance":float(d.get("distance",5)),"traffic":{"Low":1,"Medium":2,"High":3}.get(d.get("traffic"),2),"prep":float(d.get("prep",15)),"weather":int(d.get("weather",1)),"hour":int(d.get("hour",18))}])
    eta=max(5,round(float(ETA_MODEL.predict(x)[0])))
    return jsonify(eta_min=eta,arrival=(datetime.now()+pd.Timedelta(minutes=eta)).strftime("%I:%M %p"),note="Demo-trained Random Forest model; validate with real delivery records.")

@app.get("/api/health")
def health():
    return jsonify(status="online",backend="Flask + Python",database="SQLite",ml="Random Forest")

init_db()

if __name__=="__main__":
    app.run(debug=True,host="0.0.0.0",port=5000)
