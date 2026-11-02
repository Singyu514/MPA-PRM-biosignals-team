# Application project I: Biosignals
Computer-Aided Medical Diagnostics (MPA-PRM) · FEEC BUT · 2026/27

## Team
Team name (your start-up): Heartbeater  
Members: Sing-Yu Lin, Maxime Brière  

## The task
Develop the software of a medical device that estimates the heart rate from a 9.5 s smartphone camera PPG record.

## Output verification
Inference execution:
```bash
pip install -r requirements.txt
python predict.py --data <folder> --out predictions.csv
