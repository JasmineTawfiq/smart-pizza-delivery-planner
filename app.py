
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import heapq, random, math
from datetime import datetime, timedelta

st.set_page_config(page_title="RouteX | Smart Pizza Planner", page_icon="🍕", layout="wide")

# --------------------------- STYLE ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
.stApp {background: radial-gradient(circle at 85% 0%, #252033 0%, #11131d 38%, #0c1018 100%); color:#f5f5f7;}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#171b28,#10131c); border-right:1px solid #292d3b;}
.block-container {padding-top:2rem; padding-bottom:3rem; max-width:1500px;}
h1,h2,h3 {color:#fff !important; letter-spacing:-.6px;}
p, label, .stMarkdown {color:#c9ccd6;}
div[data-testid="stMetric"] {background:linear-gradient(145deg,rgba(37,42,58,.92),rgba(24,28,40,.92)); border:1px solid #34394a; padding:18px 20px; border-radius:18px; box-shadow:0 12px 30px rgba(0,0,0,.18);}
div[data-testid="stMetricLabel"] {color:#aeb4c4;}
div[data-testid="stMetricValue"] {color:#fff;}
.hero {padding:28px 30px; border-radius:24px; background:linear-gradient(115deg,#292236 0%,#202536 48%,#39221e 100%); border:1px solid #454052; margin-bottom:22px; position:relative; overflow:hidden;}
.hero:after {content:'🍕'; position:absolute; right:35px; top:8px; font-size:100px; opacity:.18; transform:rotate(-18deg);}
.eyebrow {color:#ffad57; font-size:12px; font-weight:800; letter-spacing:2px;}
.hero h1 {font-size:34px; margin:8px 0 6px;}
.hero p {color:#c8c6d0; margin:0; max-width:650px;}
.section-kicker {color:#ff9d45; font-weight:800; letter-spacing:1.6px; font-size:11px; text-transform:uppercase;}
.panel {background:rgba(27,32,46,.82); border:1px solid #34394a; border-radius:20px; padding:20px; margin-bottom:16px;}
.pill {display:inline-block; background:#3a2a23; color:#ffb36d; padding:5px 10px; border-radius:30px; font-size:11px; font-weight:700;}
div.stButton > button {background:linear-gradient(100deg,#ff8b38,#e94b3c); color:white; border:0; border-radius:11px; font-weight:700; padding:.55rem 1.1rem;}
div.stButton > button:hover {background:linear-gradient(100deg,#ffa34d,#f15a48); color:white; border:0;}
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"], .stDateInput input {background:#202536 !important; color:white !important; border-color:#3a4053 !important;}
[data-testid="stDataFrame"] {border:1px solid #34394a; border-radius:14px; overflow:hidden;}
hr {border-color:#303647;}
.small-muted {color:#969eaf; font-size:12px;}
</style>
""", unsafe_allow_html=True)

# --------------------------- DATA + MODEL ---------------------------
@st.cache_resource
def train_model():
    rng = np.random.default_rng(42)
    n = 1200
    distance = rng.uniform(1, 18, n)
    traffic = rng.integers(1, 6, n)
    prep = rng.uniform(8, 24, n)
    weather = rng.integers(1, 4, n)
    hour = rng.integers(10, 24, n)
    # Synthetic teaching dataset; clearly labeled as demo data.
    target = 5 + distance*2.1 + traffic*3.2 + prep*.55 + weather*2.8 + np.where((hour>=17)&(hour<=21), 6, 0) + rng.normal(0,2.2,n)
    X = pd.DataFrame({"distance_km":distance,"traffic_level":traffic,"prep_minutes":prep,"weather_level":weather,"order_hour":hour})
    X_train, X_test, y_train, y_test = train_test_split(X,target,test_size=.2,random_state=42)
    model = RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42)
    model.fit(X_train,y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    return model, mae

model, model_mae = train_model()

if "orders" not in st.session_state:
    now = datetime.now()
    st.session_state.orders = pd.DataFrame([
        {"Order ID":"PX-1042","Customer":"Mariam","Pizza":"Margherita","Distance (km)":3.2,"Traffic":2,"Prep (min)":14,"Weather":1,"Hour":18,"Status":"Preparing","Created":now-timedelta(minutes=8),"ETA (min)":32},
        {"Order ID":"PX-1043","Customer":"Omar","Pizza":"Pepperoni","Distance (km)":6.5,"Traffic":4,"Prep (min)":18,"Weather":1,"Hour":19,"Status":"On the way","Created":now-timedelta(minutes=19),"ETA (min)":41},
        {"Order ID":"PX-1044","Customer":"Nour","Pizza":"Veggie","Distance (km)":2.1,"Traffic":1,"Prep (min)":12,"Weather":1,"Hour":17,"Status":"Delivered","Created":now-timedelta(minutes=55),"ETA (min)":23},
        {"Order ID":"PX-1045","Customer":"Youssef","Pizza":"BBQ Chicken","Distance (km)":8.4,"Traffic":5,"Prep (min)":20,"Weather":2,"Hour":20,"Status":"Preparing","Created":now-timedelta(minutes=5),"ETA (min)":53},
    ])
if "next_id" not in st.session_state: st.session_state.next_id = 1046

# --------------------------- ALGORITHMS ---------------------------
GRAPH = {
    "Restaurant": {"A":4, "B":7},
    "A":{"Restaurant":4,"C":3,"D":6},
    "B":{"Restaurant":7,"D":2,"E":5},
    "C":{"A":3,"D":2,"Customer":7},
    "D":{"A":6,"B":2,"C":2,"E":3,"Customer":5},
    "E":{"B":5,"D":3,"Customer":4},
    "Customer":{"C":7,"D":5,"E":4}
}
COORDS={"Restaurant":(0,0),"A":(2,2),"B":(2,-2),"C":(5,3),"D":(5,0),"E":(5,-3),"Customer":(9,0)}

def shortest_path(start, goal, use_heuristic=False):
    def h(node):
        x1,y1=COORDS[node]; x2,y2=COORDS[goal]
        return math.hypot(x2-x1,y2-y1)
    pq=[(h(start) if use_heuristic else 0,0,start,[start])]
    best={start:0}; explored=[]
    while pq:
        _,cost,node,path=heapq.heappop(pq)
        if cost!=best.get(node): continue
        explored.append(node)
        if node==goal: return path,cost,explored
        for nxt,w in GRAPH[node].items():
            nc=cost+w
            if nc<best.get(nxt,float("inf")):
                best[nxt]=nc
                heapq.heappush(pq,(nc+(h(nxt) if use_heuristic else 0),nc,nxt,path+[nxt]))
    return [],float("inf"),explored

def route_distance(order):
    # order is a sequence of delivery locations; return to restaurant at end.
    route=["Restaurant"]+list(order)+["Restaurant"]
    total=0
    for a,b in zip(route,route[1:]):
        if b in GRAPH[a]: total+=GRAPH[a][b]
        else: total+=8
    return total

def hill_climb(locations, iterations=100):
    current=list(locations); random.shuffle(current)
    score=route_distance(current); history=[score]
    for _ in range(iterations):
        candidate=current[:]
        if len(candidate)>1:
            i,j=random.sample(range(len(candidate)),2); candidate[i],candidate[j]=candidate[j],candidate[i]
        s=route_distance(candidate)
        if s<score: current,score=candidate,s
        history.append(score)
    return current,score,history

def genetic_algorithm(locations, generations=80, population_size=36):
    if len(locations)<2: return list(locations),route_distance(locations),[]
    def fitness(x): return 1/(1+route_distance(x))
    pop=[random.sample(list(locations),len(locations)) for _ in range(population_size)]
    history=[]
    for _ in range(generations):
        pop.sort(key=route_distance)
        history.append(route_distance(pop[0]))
        elite=pop[:max(2,population_size//5)]
        new=[x[:] for x in elite]
        while len(new)<population_size:
            p1,p2=random.sample(elite,2)
            cut=random.randint(1,len(locations)-1)
            child=p1[:cut]+[x for x in p2 if x not in p1[:cut]]
            if random.random()<.25:
                i,j=random.sample(range(len(child)),2); child[i],child[j]=child[j],child[i]
            new.append(child)
        pop=new
    best=min(pop,key=route_distance)
    return best,route_distance(best),history

# --------------------------- NAVIGATION ---------------------------
with st.sidebar:
    st.markdown("<div style='padding:12px 8px 20px'><div style='font-size:28px;font-weight:900;color:#fff'>🍕 ROUTE<span style='color:#ff9748'>X</span></div><div class='small-muted'>SMART PIZZA DELIVERY PLANNER</div></div>",unsafe_allow_html=True)
    page=st.radio("WORKSPACE",["Overview","Order Management","ML Time Prediction","Route Optimizer","Algorithm Lab"],label_visibility="visible")
    st.markdown("---")
    st.markdown("<span class='pill'>● SYSTEM ACTIVE</span>",unsafe_allow_html=True)
    st.markdown("<div class='small-muted' style='margin-top:14px'>Demo environment · Python powered</div>",unsafe_allow_html=True)

orders=st.session_state.orders
active=int((orders["Status"]!="Delivered").sum())
delivered=int((orders["Status"]=="Delivered").sum())
avg_eta=float(orders["ETA (min)"].mean()) if len(orders) else 0

def hero(kicker,title,subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>",unsafe_allow_html=True)

# --------------------------- OVERVIEW ---------------------------
if page=="Overview":
    hero("ROUTEX / ANALYTICS CENTER","Your delivery operations, <span style='color:#ff9d45'>optimized.</span>","A smart control center for pizza orders, delivery-time prediction, and route optimization.")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Total orders",len(orders),"Live demo data")
    c2.metric("Active orders",active,"In progress")
    c3.metric("Delivered",delivered,"Completed")
    c4.metric("Average ETA",f"{avg_eta:.0f} min","Predicted")
    left,right=st.columns([1.55,1])
    with left:
        st.markdown("### Delivery performance")
        if len(orders):
            counts=orders["Status"].value_counts().rename_axis("Status").reset_index(name="Orders")
            fig=px.bar(counts,x="Status",y="Orders",color="Status",text="Orders",color_discrete_sequence=["#ff914d","#e65b4a","#5dbb91"])
            fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",showlegend=False,margin=dict(l=10,r=10,t=10,b=10),height=300)
            st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Order status")
        fig=px.pie(orders,names="Status",hole=.68,color_discrete_sequence=["#ff914d","#e65b4a","#5dbb91"])
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",margin=dict(l=5,r=5,t=10,b=10),height=300,legend=dict(orientation="h",y=-.1))
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Recent orders")
    view=orders[["Order ID","Customer","Pizza","Distance (km)","Status","ETA (min)"]].copy()
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.caption("All initial orders are sample records. Add your own orders from Order Management.")

# --------------------------- ORDER MANAGEMENT ---------------------------
elif page=="Order Management":
    hero("OPERATIONS / ORDERS","Order management","Create and monitor incoming pizza deliveries from one place.")
    with st.expander("＋ Add a new delivery order",expanded=True):
        with st.form("new_order"):
            a,b,c=st.columns(3)
            customer=a.text_input("Customer name",placeholder="e.g. Salma")
            pizza=b.selectbox("Pizza type",["Margherita","Pepperoni","BBQ Chicken","Veggie","Four Cheese","Custom"])
            distance=c.number_input("Distance (km)",min_value=.5,max_value=30.0,value=4.0,step=.5)
            d,e,f=st.columns(3)
            traffic=d.select_slider("Traffic level",options=[1,2,3,4,5],value=3)
            prep=e.number_input("Preparation time (min)",min_value=5,max_value=60,value=15)
            weather=f.selectbox("Weather",["Clear","Rain","Bad weather"])
            submitted=st.form_submit_button("Create order")
            if submitted:
                if not customer.strip(): st.error("Please enter a customer name.")
                else:
                    weather_num={"Clear":1,"Rain":2,"Bad weather":3}[weather]
                    hour=datetime.now().hour
                    features=pd.DataFrame([{"distance_km":distance,"traffic_level":traffic,"prep_minutes":prep,"weather_level":weather_num,"order_hour":hour}])
                    eta=max(5,int(model.predict(features)[0]))
                    oid=f"PX-{st.session_state.next_id}"
                    row={"Order ID":oid,"Customer":customer.strip(),"Pizza":pizza,"Distance (km)":distance,"Traffic":traffic,"Prep (min)":prep,"Weather":weather_num,"Hour":hour,"Status":"Preparing","Created":datetime.now(),"ETA (min)":eta}
                    st.session_state.orders=pd.concat([st.session_state.orders,pd.DataFrame([row])],ignore_index=True)
                    st.session_state.next_id+=1
                    st.success(f"Order {oid} created · predicted ETA {eta} minutes.")
                    st.rerun()
    st.markdown("### Manage existing orders")
    if len(orders):
        edited=st.data_editor(orders[["Order ID","Customer","Pizza","Status","ETA (min)"]],use_container_width=True,hide_index=True,
            column_config={"Order ID":st.column_config.TextColumn(disabled=True),"Status":st.column_config.SelectboxColumn(options=["Preparing","On the way","Delivered"])})
        if st.button("Save order updates"):
            updated=st.session_state.orders.copy()
            for idx,row in edited.iterrows():
                mask=updated["Order ID"]==row["Order ID"]
                updated.loc[mask,"Status"]=row["Status"]
                updated.loc[mask,"ETA (min)"]=int(row["ETA (min)"])
            st.session_state.orders=updated
            st.success("Order updates saved.")
            st.rerun()
    else: st.info("No orders yet. Add your first delivery above.")

# --------------------------- ML PREDICTION ---------------------------
elif page=="ML Time Prediction":
    hero("INTELLIGENCE / MACHINE LEARNING","Predict delivery time","Estimate delivery duration from distance, traffic, preparation time, weather, and rush-hour conditions.")
    st.markdown("<div class='panel'><span class='section-kicker'>Prediction engine</span><h3>Configure a delivery scenario</h3><p class='small-muted'>The model is a Random Forest regressor trained on generated demonstration data. Replace it with real historical delivery data for real-world accuracy.</p></div>",unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        distance=st.slider("Delivery distance (km)",1.0,25.0,5.0,.5)
        traffic=st.slider("Traffic intensity",1,5,3)
        prep=st.slider("Pizza preparation (minutes)",5,45,15)
    with b:
        weather=st.selectbox("Weather condition",["Clear","Rain","Bad weather"])
        hour=st.slider("Order hour",10,23,18)
        st.metric("Model validation MAE",f"{model_mae:.1f} min","Demo test split")
    if st.button("⚡ Predict delivery time",use_container_width=True):
        w={"Clear":1,"Rain":2,"Bad weather":3}[weather]
        x=pd.DataFrame([{"distance_km":distance,"traffic_level":traffic,"prep_minutes":prep,"weather_level":w,"order_hour":hour}])
        pred=max(5,float(model.predict(x)[0]))
        st.markdown("---")
        x1,x2,x3=st.columns(3)
        x1.metric("Estimated delivery",f"{pred:.0f} min")
        x2.metric("Estimated arrival", (datetime.now()+timedelta(minutes=pred)).strftime("%I:%M %p"))
        x3.metric("Confidence note","Demo model","Not production calibrated")
        st.progress(min(1,pred/90),text="Estimated delivery duration")
        st.info("This is an educational prototype. Prediction quality depends on the quality and quantity of real training data.")

# --------------------------- ROUTE OPTIMIZER ---------------------------
elif page=="Route Optimizer":
    hero("NAVIGATION / PATHFINDING","Find the smartest route","Compare Uniform Cost Search (UCS) and A* on a sample delivery road network.")
    st.markdown("<div class='panel'><span class='section-kicker'>Network map</span><p class='small-muted'>Illustrative road network. Edge labels represent travel cost in minutes.</p></div>",unsafe_allow_html=True)
    edge_x=[]; edge_y=[]; edge_text=[]
    for u,neigh in GRAPH.items():
        for v,w in neigh.items():
            if u<v:
                x0,y0=COORDS[u]; x1,y1=COORDS[v]
                edge_x += [x0,x1,None]; edge_y += [y0,y1,None]
                edge_text.append(( (x0+x1)/2,(y0+y1)/2,str(w)))
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=2,color="#555d70"),hoverinfo="none"))
    for x,y,t in edge_text:
        fig.add_annotation(x=x,y=y,text=t,showarrow=False,font=dict(color="#ffbd78",size=11),bgcolor="#222838")
    nodes=list(COORDS)
    fig.add_trace(go.Scatter(x=[COORDS[n][0] for n in nodes],y=[COORDS[n][1] for n in nodes],mode="markers+text",text=nodes,textposition="top center",marker=dict(size=20,color=["#ff8d43" if n=="Restaurant" else "#e85a49" if n=="Customer" else "#6879a5" for n in nodes],line=dict(width=2,color="#fff")),textfont=dict(color="white")))
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=400,showlegend=False,margin=dict(l=10,r=10,t=10,b=10),xaxis=dict(visible=False),yaxis=dict(visible=False))
    st.plotly_chart(fig,use_container_width=True)
    algo=st.radio("Choose pathfinding algorithm",["Uniform Cost Search (UCS)","A* Search"],horizontal=True)
    if st.button("Calculate shortest route"):
        path,cost,explored=shortest_path("Restaurant","Customer",algo.startswith("A*"))
        q1,q2,q3=st.columns(3)
        q1.metric("Total route cost",f"{cost} min")
        q2.metric("Nodes explored",len(explored))
        q3.metric("Algorithm", "A*" if algo.startswith("A*") else "UCS")
        st.success("  →  ".join(path))
        st.caption("Exploration order: "+" → ".join(explored))

# --------------------------- ALGORITHM LAB ---------------------------
elif page=="Algorithm Lab":
    hero("RESEARCH / ALGORITHM LAB","Experiment. Optimize. Deliver.","Explore heuristic search and evolutionary optimization with live result charts.")
    tab1,tab2=st.tabs(["Hill Climbing","Genetic Algorithm"])
    locations=["A","B","C","D","E"]
    with tab1:
        st.markdown("### Hill Climbing · local search")
        st.write("Repeatedly tests a neighboring delivery order and keeps a change when it reduces the total route cost.")
        iterations=st.slider("Maximum iterations",20,300,120,20,key="hc_iter")
        if st.button("▶ Run Hill Climbing",key="hc_run"):
            random.seed(12)
            best,cost,hist=hill_climb(locations,iterations)
            st.session_state.hc_result=(best,cost,hist)
        if "hc_result" in st.session_state:
            best,cost,hist=st.session_state.hc_result
            a,b=st.columns(2); a.metric("Optimized route cost",f"{cost} min"); b.metric("Delivery sequence"," → ".join(best))
            chart=pd.DataFrame({"Iteration":range(len(hist)),"Route cost (min)":hist})
            fig=px.line(chart,x="Iteration",y="Route cost (min)",markers=False)
            fig.update_traces(line=dict(color="#ff994f",width=3))
            fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=300)
            st.plotly_chart(fig,use_container_width=True)
    with tab2:
        st.markdown("### Genetic Algorithm · population-based search")
        st.write("Creates a population of delivery sequences, selects better routes, then applies crossover and mutation over generations.")
        generations=st.slider("Generations",20,200,80,10,key="ga_gen")
        population=st.slider("Population size",10,80,36,2,key="ga_pop")
        if st.button("🧬 Run Genetic Algorithm",key="ga_run"):
            random.seed(24)
            best,cost,hist=genetic_algorithm(locations,generations,population)
            st.session_state.ga_result=(best,cost,hist)
        if "ga_result" in st.session_state:
            best,cost,hist=st.session_state.ga_result
            a,b=st.columns(2); a.metric("Best route cost",f"{cost} min"); b.metric("Best sequence"," → ".join(best))
            chart=pd.DataFrame({"Generation":range(1,len(hist)+1),"Best route cost (min)":hist})
            fig=px.line(chart,x="Generation",y="Best route cost (min)",markers=True)
            fig.update_traces(line=dict(color="#e85b4b",width=3))
            fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=300)
            st.plotly_chart(fig,use_container_width=True)
    st.markdown("---")
    st.caption("The road network and order locations are illustrative sample data for demonstrating the algorithms.")

st.markdown("<hr><div style='text-align:center;color:#737d91;font-size:11px'>ROUTEX · SMART PIZZA DELIVERY TIME PLANNER · PYTHON PROTOTYPE</div>",unsafe_allow_html=True)
