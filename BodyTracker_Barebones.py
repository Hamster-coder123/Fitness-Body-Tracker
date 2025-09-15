import mediapipe as mp
import cv2
import numpy as np
import pyttsx3
import time
import os
engine = pyttsx3.init()


# mppose = mp.solutions.pose
# mpdrawing = mp.solutions.drawing_utils
# mpdrawingstyles = mp.solutions.drawing_styles




class poseextract:
    def __init__(self):
        self.mppose = mp.solutions.pose
        self.mpdrawing = mp.solutions.drawing_utils
        self.mpdrawingstyles = mp.solutions.drawing_styles
        self.pose = self.mppose.Pose()

    def anglecalc(self, a, b, c):
        a,b,c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180 / np.pi)
        if(angle > 180):
            angle = 360 - angle
        return angle
    
    def extractlm(self, frame, drawing = True):
        rgbframe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgbframe)
        if(results.pose_landmarks):
            if(drawing):
                self.mpdrawing.draw_landmarks(frame, results.pose_landmarks, self.mppose.POSE_CONNECTIONS)
            # print(results.pose_landmarks)
            landmarks = results.pose_landmarks.landmark
        return landmarks if(results.pose_landmarks) else None

    def getImplm(self, landmarks):
        importantlm = [16, 14, 12, 24, 26, 28, 11, 12, 13, 15, 23, 25]
        # landmarks = self.extractlm(frame)
        # landmarks[14].x
        output = []
        if(landmarks is not None):
            for i in importantlm:
                lmlist = [landmarks[i].x, landmarks[i].y, landmarks[i].z, landmarks[i].visibility]
                output.extend(lmlist)
        return output

    def getImpangles(self, frame):
        anglegroup = {
            "Lshoulder":[14,12,24],
            "Rshoulder":[13,11,23],
            "Lelbow":[16,14,12],
            "Relbow":[15,13,11],
            "Lhip":[11,23,25],
            "Rhip":[12,24,26],

        }
        landmarks = self.extractlm(frame)
        freelist = []
        if(landmarks is not None):
            for i in anglegroup:
                lms = anglegroup[i]
                Anglecalclist = []
                for i in lms:
                    anglelist = [landmarks[i].x, landmarks[i].y, landmarks[i].z]
                    Anglecalclist.append(anglelist)
                angles = self.anglecalc(Anglecalclist[0], Anglecalclist[1], Anglecalclist[2])
                freelist.append(angles)
            return freelist, landmarks
        return None, None

    def getinputdata(self, frame):
        angles, landmarks = self.getImpangles(frame)
        if(angles is not None):
            landmarks = self.getImplm(landmarks)
            angles.extend(landmarks)
            return angles 
        else:
            return None
        

class videoprocess:
    def __init__(self, cam = 0, videoname = 0):
        self.camname = videoname
        self.cam = cv2.VideoCapture(cam)
        self.poseextract = poseextract()
        cwd = os.getcwd()
        self.datapath = os.path.join(r"C:\Users\Bruger\Desktop\Vscode Python\Fitness_Trainer",'data')
        self.correct = os.path.join(self.datapath,"curls")
        self.incorrect = os.path.join(self.datapath,"lateral_raise")
        self.exercisemap = {
            0:"curls",
            1:"lateral raises",
            2:"pushups",
            3:"squats"

        }
        

    def processvideo(self, capturerate = 2, mode = "curls"):
        framenum = 0
        reps = 0
        armpos = "down"
        while True:
            status, frame = self.cam.read()

            if(frame is not None):
                if(framenum % capturerate == 0):

                    # landmarks = self.poseextract.extractlm(frame)
                    # angle = self.poseextract.anglecalc([landmarks[11].x, landmarks[11].y],[landmarks[13].x, landmarks[13].y], [landmarks[15].x, landmarks[15].y])
                    # elbow = [landmarks[13].x, landmarks[13].y]
                    # cv2.putText(frame, str(np.round(angle)), tuple(np.multiply(elbow, [640,480]).astype(int)), cv2.FONT_HERSHEY_COMPLEX, 2, (255,255,255), 1, cv2.LINE_AA)
                    # cv2.putText(frame, str(reps), (10,80) , cv2.FONT_HERSHEY_COMPLEX, 2, (255,255,255), 1, cv2.LINE_AA)
                    
                    
                    # if(angle >160):
                    #     armpos = "down"
                    # elif(angle < 35) and armpos == "down":
                    #     reps+=1
                        # armpos = "up"
                    importantdata = np.array(self.poseextract.getinputdata(frame))
                    if(importantdata is not None):
                        np.save(os.path.join(self.datapath, mode, f"{self.camname}_{framenum}.npy"), importantdata)
                    # print(len(importantdata),importantdata)
                framenum +=1

                # cv2.imshow("Video Capture", frame)
            
            key = cv2.waitKey(1)
            if(not status):
                break   
            
        self.cam.release()
        cv2.destroyAllWindows()
        self.poseextract.pose.close()






    def vidinference(self, model):
        framenum = 0
        reps = 0
        armpos = "down"
        while True:
            status, frame = self.cam.read()

            if(frame is not None):
            
                importantdata = np.array(self.poseextract.getinputdata(frame))
                if(importantdata.size == 54):
                    exercisedata = model.predict(importantdata.reshape(1,-1))
                    cv2.putText(frame, self.exercisemap[int(exercisedata)], (10,80) , cv2.FONT_HERSHEY_COMPLEX, 2, (255,0,0), 1, cv2.LINE_AA)
              
            
                cv2.imshow("Video Capture", frame)
    
            key = cv2.waitKey(1)
            if(not status):
                break   

        self.cam.release()
        cv2.destroyAllWindows()
        self.poseextract.pose.close()

    



# while True:
#     status, frame = cam.read()
#     rgbframe = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = pose.process(rgbframe)

#     if(results.pose_landmarks):
#         mpdrawing.draw_landmarks(frame, results.pose_landmarks, mppose.POSE_CONNECTIONS)
#         # print(results.pose_landmarks)
#         landmarks = results.pose_landmarks.landmark
    
#     angle = anglecalc([landmarks[11].x, landmarks[11].y],[landmarks[13].x, landmarks[13].y], [landmarks[15].x, landmarks[15].y])
#     elbow = [landmarks[13].x, landmarks[13].y]
#     cv2.putText(frame, str(np.round(angle)), tuple(np.multiply(elbow, [640,480]).astype(int)), cv2.FONT_HERSHEY_COMPLEX, 2, (255,255,255), 1, cv2.LINE_AA)
#     cv2.putText(frame, str(reps), (10,80) , cv2.FONT_HERSHEY_COMPLEX, 2, (255,255,255), 1, cv2.LINE_AA)
#     print(angle)
    
#     if(angle >160):
#         armpos = "down"
#     elif(angle < 35) and armpos == "down":
#         reps+=1
#         engine.say(reps)
#         engine.runAndWait()
#         time.sleep(1)
#         armpos = "up"
        

#     cv2.imshow("Video Capture", frame)

#     key = cv2.waitKey(1)
#     if(key == 27):
#         break
# cam.release()
# cv2.destroyAllWindows()
# pose.close()