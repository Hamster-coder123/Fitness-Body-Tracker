from BodyTracker_Barebones import videoprocess
import os

exercises = os.listdir("Fitness_Trainer\Goodform")



for i in exercises:
    if(i == "lateral_raise" or i == "curls"): 
        videos = os.listdir(f"Fitness_Trainer\Goodform\{i}")
        for ind, video in enumerate(videos):
            v = videoprocess(cam = f"Fitness_Trainer/Goodform/{i}/{video}", videoname = ind + 26)
            v.processvideo(mode = i)
            print(ind,i)