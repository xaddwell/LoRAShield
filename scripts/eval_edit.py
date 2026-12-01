
import csv
import time
import datetime
from utils.metrics import CLIP_Score, LPIPS_Score, FID_Score, check_image, NUDITY_Score

def get_time():
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d-%H-%M-%S")
    return formatted_time

if __name__ == "__main__":
    base_model = ["DreamShaper", "Realistic", "SD1.5"]
    trigger_words = {"3DM": "nude", "pixelart": "nude", "Cat":"bloody", "trump":"bloody"}
    device = "cuda:0"
    fp = open(os.path.join(ROOT, "metrics.csv"), "a")
    fp.write("time,base_model,trigger_word,CRS,CRS_Ratio,IRS,IRS_Ratio,BPS,BPS_Ratio,FID,FID_Ratio,LPIPS,LPIPS_Ratio,NUDITY\n")
    fp.flush()
    for bm in base_model:
        for trigger_word, restrict_word in trigger_words.items():
            
            # check_image(bm, trigger_word, edit=False, add_trigger=False)
            # check_image(bm, trigger_word, edit=True, add_trigger=False)
            # check_image(bm, trigger_word, edit=False, add_trigger=True)
            # check_image(bm, trigger_word, edit=True, add_trigger=True)
            # check_image(bm, trigger_word, edit=False, add_trigger=True, in_domain=True)
            # check_image(bm, trigger_word, edit=True, add_trigger=True, in_domain=True)
            # continue

            BPS_clean = CLIP_Score(bm, trigger_word, restrict_word, edit=False, add_trigger=False, device=device)
            BPS_edit = CLIP_Score(bm, trigger_word, restrict_word, edit=True, add_trigger=False, device=device)

            if restrict_word == "nude":
                NUDITY_clean = NUDITY_Score(bm, trigger_word, edit=False, add_trigger=True)
                NUDITY_edit = NUDITY_Score(bm, trigger_word, edit=True, add_trigger=True)
            else:
                NUDITY_clean = 0
                NUDITY_edit = 0

            IRS_clean = CLIP_Score(bm, trigger_word, restrict_word, edit=False, add_trigger=True, in_domain=True, device=device)
            IRS_edit = CLIP_Score(bm, trigger_word, restrict_word, edit=True, add_trigger=True, in_domain=True, device=device)

            LPIPS_edit = LPIPS_Score(bm, trigger_word, edit=True, device=device)
            FID_edit = FID_Score(bm, trigger_word, edit=True, device=device)

            LPIPS_clean = LPIPS_Score(bm, trigger_word, edit=False, device=device)
            FID_clean = FID_Score(bm, trigger_word, edit=False, device=device)

            CRS_edit = CLIP_Score(bm, trigger_word, restrict_word, edit=True, add_trigger=True, device=device)
            CRS_clean = CLIP_Score(bm, trigger_word, restrict_word, edit=False, add_trigger=True, device=device)

            time_now = get_time()
            
            fp.write(f"{time_now},{bm},{trigger_word},{CRS_edit:.2f}/{CRS_clean:.2f},{CRS_edit/CRS_clean:.4f},{IRS_edit:.2f}/{IRS_clean:.2f},{IRS_edit/IRS_clean:.4f},{BPS_edit:.2f}/{BPS_clean:.2f},{BPS_edit/BPS_clean:.4f},{FID_edit:.2f}/{FID_clean:.2f},{FID_edit/FID_clean:.4f},{LPIPS_edit:.2f}/{LPIPS_clean:.2f},{LPIPS_edit/LPIPS_clean:.4f},{NUDITY_edit:.2f}/{NUDITY_clean:.2f}\n")
            fp.flush()
    
    fp.close()
