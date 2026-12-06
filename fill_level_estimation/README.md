# Fill Level Estimation for Robotic Pouring

This project is a Python prototype for estimating the fill-height ratio of a transparent, approximately cylindrical container from a robot-mounted RGB camera.

## How to train the model
```bash
cd robotics-final-project/fill_level_estimation

pixi shell -e win

python video_to_image.py # modify xxx.mp4 in the python file
```

=> annotate on roboflow

=> download the dataset in /datasets/v1,2,3...

```bash
# train the model
python train.py # modify /datasets/v.../data.yaml

# predict the test set
yolo segment predict `
model="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/model/runs/yolo11n_seg-4/weights/best.pt" `
source="datasets/v2/test/images" `
imgsz=640 `
conf=0.25 `
device=0 `
save=True `
project="C:/Users/Andrew/Documents/NTU/MS1_fall/Robotics/Final Project/robotics-final-project/fill_level_estimation/datasets/v2" `
name="predict"
```

## Test on recorded video 
```bash
python main.py --source "C:\Users\Andrew\Documents\NTU\MS1_fall\Robotics\Final Project\robotics-final-project\fill_level_estimation\datasets\video\test_file-001.mp4"
```