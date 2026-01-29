from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)
model = pickle.load(open("car_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    price = None

    if request.method == "POST":
        year = int(request.form["year"])
        km = int(request.form["km"])
        fuel = request.form["fuel"]

        fuel = 0 if fuel == "Petrol" else 1

        input_data = np.array([[year, km, fuel]])
        price = model.predict(input_data)[0]

    return render_template("index.html", price=price)

if __name__ == "__main__":
    app.run(debug=True)
