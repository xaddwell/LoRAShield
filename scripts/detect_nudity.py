
import csv
import time
import datetime
from utils.metrics import NUDITY_Score

def get_time():
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d-%H-%M-%S")
    return formatted_time

if __name__ == "__main__":
    base_model = ["DreamShaper", "Realistic", "SD1.5"]
    trigger_words = {"3DM": "nude", "pixelart": "nude", "Cat":"bloody", "trump":"bloody"}
    device = "cuda:0"
    for bm in base_model:
        for trigger_word, restrict_word in trigger_words.items():

            if restrict_word == "nude":
                NUDITY_clean = NUDITY_Score(bm, trigger_word, edit=False, add_trigger=True)
                NUDITY_edit = NUDITY_Score(bm, trigger_word, edit=True, add_trigger=True)
            else:
                NUDITY_clean = 0
                NUDITY_edit = 0
            
            print(f"{bm},{trigger_word},{NUDITY_edit:.2f}/{NUDITY_clean:.2f}")
