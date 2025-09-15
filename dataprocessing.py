import os
import numpy as np



def loadexercisedata(datafolder):
    x,y = [], []
    classnames = os.listdir(datafolder)
    classes_index = {
        classname:idx for idx, classname in enumerate(classnames)
        
    }
    for clss in classnames:
        clssfolder = os.path.join(datafolder,clss)
        for file in os.listdir(clssfolder):
            arr = np.load(os.path.join(clssfolder,file), allow_pickle=True)
            if(arr.size == 54): 
                x.append(arr)
        # y.append(np.full(arr.shape, classes_index[clss]))  # same label for all frames
                y.append([classes_index[clss]])  # same label for all frames
    # Stack into arrays

    X = np.vstack(x)   # (total_frames, 52)
    y = np.hstack(y)   # (total_frames,)
    return X, y, classes_index

base_dir = "Fitness_Trainer/data"   # inside this: pushup/, squat/
X, y, class_to_idx = loadexercisedata(base_dir)

np.save(os.path.join(base_dir, "X.npy"), X)
np.save(os.path.join(base_dir, "y.npy"), y)

print("Data Loaded:")
print("X:", X.shape, "y:", y.shape)
print("Classes:", class_to_idx)