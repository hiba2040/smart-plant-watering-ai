
import math
import tkinter as tk
from tkinter import END, filedialog
import random
from Perceptron import Perceptron
from Plant import Plant

data = []
plant_counter = 1

selected_file = ""
accuracy = 0
mse = 0
model = None

def load_dataset_and_train():
    global selected_file, data, accuracy, mse, model

    file_path = filedialog.askopenfilename(
        title="Select CSV File",
        filetypes=[("CSV Files", "*.csv")]
    )

    if file_path == "":
        return

    selected_file = file_path
    data = []

    try:
        with open(selected_file, "r", encoding="utf-8-sig") as file:
            lines = file.readlines()

        for line in lines[1:]:
            line = line.strip()
            if line == "":
                continue

            values = line.split(',')

            soil_moisture = float(values[0])
            last_watered = float(values[1])
            plant_type = float(values[2])
            needs_water = int(values[3])

            data.append([soil_moisture, last_watered, plant_type, needs_water])

        X = []
        y = []

        for row in data:
            features = [row[0], row[1], row[2]]
            label = row[3]
            X.append(features)
            y.append(label)

        for i in range(len(X)):
            X[i][0] = X[i][0] / 100.0
            X[i][1] = X[i][1] / 48.0
            X[i][2] = X[i][2] / 2.0



        split_index = int(0.8 * len(X))

        X_train = X[:split_index]
        y_train = y[:split_index]

        X_test = X[split_index:]
        y_test = y[split_index:]

        if len(X_train) == 0 or len(X_test) == 0:
            output.delete("1.0", END)
            output.insert(END, "Dataset is too small for training/testing split.\n")
            return



        model = Perceptron(learning_rate=0.3, epochs=30)
        model.fit(X_train, y_train)

        test_pred = model.predict(X_test)
        correct = 0
        for i in range(len(y_test)):
            if test_pred[i] == y_test[i]:
                correct += 1

        accuracy = correct / len(y_test)

        mse = 0
        for i in range(len(y_test)):
            error = y_test[i] - test_pred[i]
            mse += error ** 2

        mse = mse / len(y_test)

        output.delete("1.0", END)
        output.insert(END, "Dataset loaded successfully.\n\n")
        output.insert(END, f"File: {selected_file}\n")
        output.insert(END, f"Training samples: {len(X_train)}\n")
        output.insert(END, f"Testing samples: {len(X_test)}\n")
        output.insert(END, f"Accuracy = {accuracy * 100:.2f}%\n")
        output.insert(END, f"MSE Loss = {mse:.4f}\n")

    except Exception as e:
        output.delete("1.0", END)
        output.insert(END, f"Error loading file:\n{e}\n")


def predict_plant(model, plant):
    x = [
        plant.soil_moisture / 100.0,
        plant.last_watered / 48.0,
        plant.plant_type / 2.0
    ]
    return model.predict_one(x)



def distance(plant1, plant2):
    dx = plant1.x - plant2.x
    dy = plant1.y - plant2.y
    return math.sqrt(dx * dx + dy * dy)



def calculate_cost(sequence, all_plants):
    missed = 0
    extra = 0
    total_distance = 0.0

    needs_water_ids = []
    for plant in all_plants:
        if plant.pred_need_water == 1:
            needs_water_ids.append(plant.plant_id)

    sequence_ids = []
    for plant in sequence:
        sequence_ids.append(plant.plant_id)

   
    for pid in needs_water_ids:
        if pid not in sequence_ids:
            missed += 1

   
    for plant in sequence:
        if plant.pred_need_water == 0:
            extra += 1

    for i in range(len(sequence) - 1):
        total_distance += distance(sequence[i], sequence[i + 1])

    cost = (missed * 10) + total_distance + (extra * 2)
    return cost, total_distance



def show_learning_curve():
    if model is None:
        output.delete("1.0", END)
        output.insert(END, "Please load a dataset first.\n")
        return
    
    win1 = tk.Toplevel(window)
    win1.title("Errors per Epoch")
    win1.geometry("500x400")

    canvas1 = tk.Canvas(win1, width=500, height=400, bg="white")
    canvas1.pack()

    margin = 50
    w = 500
    h = 400
    canvas1.create_line(margin, margin, margin, h - margin, width=2)
    canvas1.create_line(margin, h - margin, w - margin, h - margin, width=2)
    canvas1.create_text(w // 2, 15, text="Errors per Epoch", font=("Arial", 12, "bold"))
    canvas1.create_text(w // 2, h - 10, text="Epoch", font=("Arial", 10))

    errors = model.errors_per_epoch
    if len(errors) == 0:
        canvas1.create_text(w // 2, h // 2, text="No data yet", font=("Arial", 12))
    else:
        max_err = max(errors) if max(errors) > 0 else 1
        num_epochs = len(errors)
        plot_w = w - 2 * margin
        plot_h = h - 2 * margin

        for step in range(0, max_err + 1, max(1, max_err // 5)):
            y_pos = h - margin - int((step / max_err) * plot_h)
            canvas1.create_line(margin, y_pos, w - margin, y_pos, fill="#dddddd")
            canvas1.create_text(margin - 10, y_pos, text=str(step), font=("Arial", 8), anchor="e")

        points = []
        for i in range(num_epochs):
            x = margin + int((i / max(num_epochs - 1, 1)) * plot_w)
            y = h - margin - int((errors[i] / max_err) * plot_h)
            points.append((x, y))
            canvas1.create_oval(x - 3, y - 3, x + 3, y + 3, fill="red", outline="red")

        for i in range(len(points) - 1):
            canvas1.create_line(points[i][0], points[i][1],
                                points[i+1][0], points[i+1][1],
                                fill="red", width=2)

    

    win2 = tk.Toplevel(window)
    win2.title("Accuracy per Epoch")
    win2.geometry("500x400")

    canvas2 = tk.Canvas(win2, width=500, height=400, bg="white")
    canvas2.pack()

    canvas2.create_line(margin, margin, margin, h - margin, width=2)
    canvas2.create_line(margin, h - margin, w - margin, h - margin, width=2)
    canvas2.create_text(w // 2, 15, text="Accuracy per Epoch", font=("Arial", 12, "bold"))
    canvas2.create_text(w // 2, h - 10, text="Epoch", font=("Arial", 10))

    accuracy_list = model.accuracy_per_epoch
    if len(accuracy_list) == 0:
        canvas2.create_text(w // 2, h // 2, text="No data yet", font=("Arial", 12))
   
   
    else:
        num_epochs = len(accuracy_list)
        plot_w = w - 2 * margin
        plot_h = h - 2 * margin

      
        for step in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            y_pos = h - margin - int(step * plot_h)
            canvas2.create_line(margin, y_pos, w - margin, y_pos, fill="#dddddd")
            canvas2.create_text(margin - 10, y_pos,
                                text=str(int(step * 100)) + "%",
                                font=("Arial", 8), anchor="e")



        points = []
        for i in range(num_epochs):
            x = margin + int((i / max(num_epochs - 1, 1)) * plot_w)
            y = h - margin - int(accuracy_list[i] * plot_h)
            points.append((x, y))
            canvas2.create_oval(x - 3, y - 3, x + 3, y + 3, fill="blue", outline="blue")

        for i in range(len(points) - 1):
            canvas2.create_line(points[i][0], points[i][1],
                                points[i+1][0], points[i+1][1],
                                fill="blue", width=2)


def copy_seq(seq):
    new_seq = []
    for item in seq:
        new_seq.append(item)
    return new_seq


def swap_two_plants(sequence):
    new_sequence = copy_seq(sequence)

    if len(new_sequence) < 2:
        return new_sequence

    indices = random.sample(range(len(new_sequence)), 2)
    i = indices[0]
    j = indices[1]

    temp = new_sequence[i]
    new_sequence[i] = new_sequence[j]
    new_sequence[j] = temp

    return new_sequence

def simulated_annealing(plants_to_water, all_plants):
    current_solution = copy_seq(plants_to_water)
    random.shuffle(current_solution)

    current_cost, current_distance = calculate_cost(current_solution, all_plants)

    best_solution = copy_seq(current_solution)
    best_cost = current_cost
    best_distance = current_distance

    temperature = 100.0
    cooling_rate = 0.95
    min_temperature = 0.1

    sa_steps = []
    start_order = [plant.plant_id for plant in current_solution]
    sa_steps.append(f"Start order: {start_order}")
    sa_steps.append(f"Start cost: {current_cost:.2f}")

    while temperature > min_temperature:
        for _ in range(100):
            new_solution = swap_two_plants(current_solution)
            new_cost, new_distance = calculate_cost(new_solution, all_plants)

            delta = new_cost - current_cost

            if delta < 0:
                current_solution = new_solution
                current_cost = new_cost
                current_distance = new_distance
                sa_steps.append(f"Accepted better solution, cost = {current_cost:.2f}")
            else:
                probability = math.exp(-delta / temperature)
                rand_value = random.random()

                if rand_value < probability:
                    current_solution = new_solution
                    current_cost = new_cost
                    current_distance = new_distance
                    sa_steps.append(f"Accepted worse solution probabilistically, cost = {current_cost:.2f}")

            if current_cost < best_cost:
                best_solution = copy_seq(current_solution)
                best_cost = current_cost
                best_distance = current_distance
                best_ids = [plant.plant_id for plant in best_solution]
                sa_steps.append(f"New best order: {best_ids}, best cost = {best_cost:.2f}")

        temperature = temperature * cooling_rate
        sa_steps.append(f"Temperature decreased to {temperature:.2f}")

    return best_solution, best_cost, best_distance, sa_steps


garden_plants = []
select_random_plants = []


def generate_random_plants():
    global select_random_plants

    output.delete("1.0", END)

    if len(garden_plants) == 0:
        output.insert(END, "Please add plants first.\n")
        return

    if entry_random_count.get() == "":
        output.insert(END, "Enter number of plants first.\n")
        return

    try:
        number = int(entry_random_count.get())
    except ValueError:
        output.delete("1.0", END)
        output.insert(END, "Please enter a valid integer for random plant count.\n")
        return

    if number > len(garden_plants):
        output.insert(END, "Number is bigger than available plants.\n")
        return

    select_random_plants = random.sample(garden_plants, number)

    output.insert(END, "Random Plants Selected:\n\n")
    for plant in select_random_plants:
        output.insert(END, f"Plant {plant.plant_id}\n")

    draw_garden(select_random_plants)


def add_plant():
    global plant_counter

    try:
        soil = float(entry_soil.get())
        last = float(entry_last.get())
        plant_type = int(entry_type.get())
        x = float(entry_x.get())
        y = float(entry_y.get())
    except ValueError:
        output.delete("1.0", END)
        output.insert(END, "Please enter valid numeric values.\n")
        return

    if not (0 <= soil <= 100):
        output.delete("1.0", END)
        output.insert(END, "Soil Moisture must be between 0 and 100.\n")
        return

    if not (0 <= last <= 48):
        output.delete("1.0", END)
        output.insert(END, "Last Watered must be between 0 and 48 hours.\n")
        return

    if plant_type not in [0, 1, 2]:
        output.delete("1.0", END)
        output.insert(END, "Plant Type must be 0 (cactus), 1 (flower), or 2 (herb).\n")
        return

    if not (0 <= x <= 10 and 0 <= y <= 10):
        output.delete("1.0", END)
        output.insert(END, "X and Y should be between 0 and 10.\n")
        return

    plant = Plant(plant_counter, soil, last, plant_type, x, y)
    garden_plants.append(plant)

    if plant.plant_type == 0:
        type_name = "Cactus"
    elif plant.plant_type == 1:
        type_name = "Flower"
    else:
        type_name = "Herb"

    output.delete("1.0", END)
    output.insert(
        END,
        f"Plant {plant_counter} added successfully.\n\n"
        f"Plant {plant_counter} Information:\n"
        f"  Soil Moisture = {plant.soil_moisture}\n"
        f"  Last Watered = {plant.last_watered} hours\n"
        f"  Plant Type = {type_name}\n"
        f"  Position = ({plant.x}, {plant.y})\n"
    )

    plant_counter += 1

    entry_soil.delete(0, END)
    entry_last.delete(0, END)
    entry_type.delete(0, END)
    entry_x.delete(0, END)
    entry_y.delete(0, END)

    draw_garden(garden_plants)

def show_accuracy():
    if model is None:
        output.delete("1.0", END)
        output.insert(END, "Please load a dataset first.\n")
        return

    output.delete("1.0", END)
    output.insert(END, "Perceptron Model Evaluation:\n\n")
    output.insert(END, f"Accuracy = {accuracy * 100:.2f}%\n")
    output.insert(END, f"MSE Loss = {mse:.4f}\n")


def run_prediction():
    if model is None:
        output.delete("1.0", END)
        output.insert(END, "Please load a dataset first.\n")
        return
    output.delete("1.0", END)

    if len(select_random_plants) > 0:
        plants_list = select_random_plants
        output.insert(END, "Using RANDOM selected plants:\n\n")
    else:
        plants_list = garden_plants
        output.insert(END, "Using ALL plants:\n\n")

    if len(plants_list) == 0:
        output.insert(END, "No plants available.\n")
        return

    output.insert(END, "Predictions:\n\n")

    for plant in plants_list:
        plant.pred_need_water = predict_plant(model, plant)

        if plant.pred_need_water == 1:
            output.insert(END, f"Plant {plant.plant_id} -> Needs water\n")
        else:
 
           output.insert(END, f"Plant {plant.plant_id} -> Does NOT need water\n")
   
    draw_garden(plants_list)




def run_optimization():
    if model is None:
     output.delete("1.0", END)
     output.insert(END, "Please load a dataset first.\n")
     return
    output.delete("1.0", END)

    if len(garden_plants) == 0:
        output.insert(END, "No plants available.\n")
        return

   
    for plant in garden_plants:
        plant.pred_need_water = predict_plant(model, plant)

  
    if len(select_random_plants) > 0:
        candidate_list = select_random_plants
        output.insert(END, "Optimizing RANDOM selected plants:\n\n")
    else:
     
        candidate_list = garden_plants
        output.insert(END, "Optimizing ALL plants:\n\n")

    if len(candidate_list) == 0:
        output.insert(END, "No plants to optimize.\n")
        return

    best_order, best_cost, best_distance, sa_steps = simulated_annealing(candidate_list, garden_plants)

    output.insert(END, "Best Watering Order:\n")
    extra_count = 0

    for i in range(len(best_order)):
        if best_order[i].pred_need_water == 1:
             status = "Needs water"
        else:
          status = "Extra watering"
          extra_count += 1

        output.insert(
            END,
            f"{i+1}. Water Plant {best_order[i].plant_id} -> {status}\n"
    )

    missed_count = 0
    best_ids = []
    for plant in best_order:
        best_ids.append(plant.plant_id)

    for plant in garden_plants:
      if plant.pred_need_water == 1 and plant.plant_id not in best_ids:
         missed_count += 1

    output.insert(END, f"\nBest Cost = {best_cost:.2f}\n")
    output.insert(END, f"Total Distance = {best_distance:.2f}\n")
    output.insert(END, f"Extra Watering Count = {extra_count}\n")
    output.insert(END, f"Missed Plants Count = {missed_count}\n")

    output.insert(END, "\nSA Optimization Steps (first 15):\n")
    for i, step in enumerate(sa_steps[:15], start=1):
        output.insert(END, f"{i}. {step}\n")



def reset_selection():
    global select_random_plants

    select_random_plants = []

    output.delete("1.0", END)
    output.insert(END, "Random selection cleared. Now using ALL plants.\n")

    draw_garden(garden_plants)



    
def draw_garden(plants_list=None):
    garden_canvas.delete("all")

    garden_canvas.create_rectangle(20, 20, 470, 230, outline="#528D4A", width=2)

    if plants_list is None:
        plants_list = garden_plants

    if len(plants_list) == 0:
        garden_canvas.create_text(210, 110, text="No plants to display", font=("Arial", 12))
        return

    for plant in plants_list:
        canvas_x = 40 + (plant.x * 40)
        canvas_y = 210 - (plant.y * 18)
        

    
        if plant.pred_need_water == 1:
            color = "red"
        else:
            color = "green"

        garden_canvas.create_oval(
            canvas_x - 8, canvas_y - 8,
            canvas_x + 8, canvas_y + 8,
            fill=color, outline="black"
        )

        garden_canvas.create_text(
            canvas_x,
            canvas_y - 14,
            text=f"P{plant.plant_id}",
            font=("Arial", 9, "bold")
        )

   
    garden_canvas.create_text(
    250, 245,
    text="Green = does NOT need water   |   Red = needs water",
    font=("Segoe UI", 9)
)






window = tk.Tk()
window.title("Smart Plant Watering Scheduler")
window.geometry("1100x760")
window.configure(bg="#eaf4f4")

title_label = tk.Label(
    window,
    text="Smart Plant Watering Scheduler",
    font=("Segoe UI", 24, "bold"),
    bg="#ededed",
    fg="#12343b"
) 


title_label.pack(pady=18)
title_label.pack(pady=12)

main_frame = tk.Frame(window, bg="#eaf4f4")
main_frame.pack(fill="both", expand=True, padx=15, pady=10)

left_frame = tk.Frame(main_frame, bg="#ffffff", bd=2, relief="groove")
left_frame.pack(side="left", fill="both", padx=(0, 12), pady=6)

right_frame = tk.Frame(main_frame, bg="#ffffff", bd=2, relief="groove")
right_frame.pack(side="right", fill="both", expand=True, pady=6)

form_title = tk.Label(
    left_frame,
    text="Plant Information",
    font=("Segoe UI", 16, "bold"),
    bg="#ffffff",
    fg="#12343b"
)
form_title.grid(row=0, column=0, columnspan=2, pady=(18, 20), padx=20)
label_style = {
    "bg": "#ffffff",
    "font": ("Segoe UI", 11, "bold"),
    "fg": "#2d545e"
}

entry_style = {
    "width": 20,
    "font": ("Segoe UI", 11),
    "bd": 2,
    "relief": "groove",
    "justify": "center"
}
tk.Label(left_frame, text="Soil Moisture", **label_style).grid(row=2, column=0, sticky="w", padx=20, pady=8)
entry_soil = tk.Entry(left_frame, **entry_style)
entry_soil.grid(row=2, column=1, padx=20, pady=8)

tk.Label(left_frame, text="Last Watered", **label_style).grid(row=3, column=0, sticky="w", padx=20, pady=8)
entry_last = tk.Entry(left_frame, **entry_style)
entry_last.grid(row=3, column=1, padx=20, pady=8)

tk.Label(left_frame, text="Plant Type (0/1/2)", **label_style).grid(row=4, column=0, sticky="w", padx=20, pady=8)
entry_type = tk.Entry(left_frame, **entry_style)
entry_type.grid(row=4, column=1, padx=20, pady=8)

tk.Label(left_frame, text="X Position", **label_style).grid(row=5, column=0, sticky="w", padx=20, pady=8)
entry_x = tk.Entry(left_frame, **entry_style)
entry_x.grid(row=5, column=1, padx=20, pady=8)

tk.Label(left_frame, text="Y Position", **label_style).grid(row=6, column=0, sticky="w", padx=20, pady=8)
entry_y = tk.Entry(left_frame, **entry_style)
entry_y.grid(row=6, column=1, padx=20, pady=8)

tk.Label(left_frame, text="Random Plant Count", **label_style).grid(row=7, column=0, sticky="w", padx=20, pady=8)
entry_random_count = tk.Entry(left_frame, **entry_style)
entry_random_count.grid(row=7, column=1, padx=20, pady=8)

button_frame = tk.Frame(left_frame, bg="white")
button_frame.grid(row=8, column=0, columnspan=2, pady=18)
canvas_title = tk.Label(
    right_frame,
    text="Garden Map",
    font=("Segoe UI", 16, "bold"),
    bg="#ffffff",
    fg="#12343b"
)
canvas_title.pack(pady=(16, 8))

garden_canvas = tk.Canvas(
    right_frame,
    width=500,
    height=260,
    bg="#f4fbf2",
    bd=2,
    relief="groove",
    highlightthickness=0
)
garden_canvas.pack(padx=12, pady=(0, 10))
button_style = {
    "width": 15,
    "font": ("Segoe UI", 11, "bold"),
    "bg": "#2bb3c0",
    "fg": "white",
    "activebackground": "#239aa5",
    "activeforeground": "white",
    "bd": 0,
    "cursor": "hand2",
    "pady": 6
}

reset_button_style = {
    "width": 15,
    "font": ("Segoe UI", 11, "bold"),
    "bg": "#e74c3c",
    "fg": "white",
    "activebackground": "#c0392b",
    "activeforeground": "white",
    "bd": 0,
    "cursor": "hand2",
    "pady": 6
}
button_frame.grid_columnconfigure(0, weight=1)
button_frame.grid_columnconfigure(1, weight=1)
tk.Button(button_frame, text="Load Dataset", command=load_dataset_and_train, **button_style).grid(row=0, column=0, padx=5, pady=6)

tk.Button(button_frame, text="Add Plant", command=add_plant, **button_style).grid(row=0, column=1, padx=5, pady=6)

tk.Button(button_frame, text="Generate Random", command=generate_random_plants, **button_style).grid(row=1, column=0, padx=5, pady=6)

tk.Button(button_frame, text="Reset Selection", command=reset_selection, **reset_button_style).grid(row=1, column=1, padx=5, pady=6)

tk.Button(button_frame, text="Run Prediction", command=run_prediction, **button_style).grid(row=2, column=0, padx=5, pady=6)

tk.Button(button_frame, text="Run Optimization", command=run_optimization, **button_style).grid(row=2, column=1, padx=5, pady=6)

tk.Button(button_frame, text="Show Learning Curve", command=show_learning_curve, **button_style).grid(row=3, column=0, padx=5, pady=6)

tk.Button(button_frame, text="Model Evaluation", command=show_accuracy, **button_style).grid(row=3, column=1, padx=5, pady=6)

output_title = tk.Label(
    right_frame,
    text="Results",
    font=("Segoe UI", 16, "bold"),
    bg="#ffffff",
    fg="#12343b"
)
output_title.pack(pady=(14, 8))

output = tk.Text(
    right_frame,
    height=12,
    width=62,
    font=("Consolas", 12),
    bd=2,
    relief="groove",
    wrap="word",
    padx=12,
    pady=12,
    bg="#fdfdfd",
    fg="#222222"
)
output.pack(fill="both", expand=True, padx=12, pady=(0, 12))

window.mainloop()