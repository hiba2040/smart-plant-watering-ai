class Plant:
    def __init__(self, plant_id, soil_moisture, last_watered, plant_type, x, y):
        self.plant_id = plant_id
        self.soil_moisture = soil_moisture
        self.last_watered = last_watered
        self.plant_type = plant_type
        self.x = x
        self.y = y
        self.pred_need_water = 0