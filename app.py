import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from flask import Flask, render_template, request, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import threading
import time
import pandas as pd
import joblib
from features.navigation_filter import add_k_sogl
from features.window_features import add_window_features
from data.fetch_opensky import fetch_all_states   # public data

# Global alert storage
alerts = []

app = Flask(__name__)
app.secret_key = "your-secret-key-change-it"

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

class User(UserMixin):
    def __init__(self, id):
        self.id = id

users = {"admin": {"password": "password"}}

@login_manager.user_loader
def load_user(user_id):
    if user_id in users:
        return User(user_id)
    return None

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        if username in users and users[username]["password"] == password:
            user = User(username)
            login_user(user)
            return redirect(url_for("dashboard"))
        else:
            return "Invalid credentials", 401
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")

@app.route("/api/alerts")
@login_required
def api_alerts():
    return {"alerts": alerts[-20:]}   # last 20 alerts

# Detection thread function
def detection_worker():
    global alerts
    model = joblib.load("models/spoofing_detector.pkl")
    cache = {}   # per aircraft message cache

    while True:
        df = fetch_all_states()
        if df.empty:
            time.sleep(5)
            continue

        for icao, group in df.groupby("icao24"):
            msgs = group.to_dict(orient="records")
            if icao not in cache:
                cache[icao] = []
            # Avoid duplicates by time
            existing_times = {m["time_position"] for m in cache[icao]}
            new_msgs = [m for m in msgs if m["time_position"] not in existing_times]
            if not new_msgs:
                continue
            cache[icao].extend(new_msgs)
            cache[icao] = sorted(cache[icao], key=lambda x: x["time_position"])[-20:]

            df_icao = pd.DataFrame(cache[icao])
            df_icao = add_k_sogl(df_icao)
            df_icao = add_window_features(df_icao, window=min(10, len(df_icao)))
            last = df_icao.iloc[-1]
            features = [last["K_sogl"], last["K_mean"], last["K_std"],
                        last["K_min"], last["K_max"], last["acc"],
                        last["jerk"], last["velocity"], last["vertical_rate"]]
            pred = model.predict([features])[0]
            if pred == 1:
                alert = {
                    "icao": icao,
                    "time": str(last["time_position"]),
                    "K_sogl": last["K_sogl"]
                }
                alerts.append(alert)
                # Keep only recent 100 alerts to avoid memory bloat
                if len(alerts) > 100:
                    alerts = alerts[-100:]
                print(f"ALERT: {alert}")
        time.sleep(5)

if __name__ == "__main__":
    # Start detection thread
    thread = threading.Thread(target=detection_worker, daemon=True)
    thread.start()
    app.run(debug=True)
    