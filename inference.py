import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import Counter
import time
from BodyTracker_Barebones import videoprocess, poseextract
import os

model = joblib.load("Fitness_Trainer\models\lgbm_model.pth")

# vp = videoprocess()
# vp.vidinference(model)


videos = os.listdir("Fitness_Trainer/testvids")



for ind, i in enumerate(videos):
    video = videoprocess(cam = f"Fitness_Trainer/testvids/{i}" )
    video.vidinference(model)
    print(ind,i)