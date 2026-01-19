# An AI Agent-Driven Personalized Health Management Assistance based on Wearable Devices

## 1. Introduction
This project generates an end-to-end personalized health management framework that discovers multi-level lifestyle patterns from wearable sensor data and translates them into personalized health reports using an AI agent workflow. This repository provides the source codes, raw datasets, and sample output reports for 10 users in the dataset.

---

## 2. Project Objectives
- Perform **feature engineering** for the dataset.
- Perform **clustering methods** to find the lifestyle patterns for different users.
- Call **Gemini** to define each cluster and give structured health information including **Lifestyle Summary**, **Behavior Suggestions**, and **Diet Suggestions**.

---

## 3. Data
The raw data includes users' demographic attributes (Age, Gender, Weight, Height, BMI) and their lifettyle-related data (Step Count Distance Travel (Km), Blood Pressure Heart Rate (BPM), Blood Oxygen Level, Sleep Duration (minutes), Screen Time (minute), Earphone Time (minute)).

**User daily activity dataset:** https://www.kaggle.com/datasets/mdimammahdi/smart-healthcare-dailylife-dataset-wearable-device

---

## 4. Repository Structure 

```text
Project/
│
├── main/
│   ├── Health Management Assistance.py                    # The python script used for this project
│
├── Raw_Data/
│   ├── Smart Healthcare - Daily Lifestyle Dataset.csv     # The 7-day daily activity data for 100 users
│
│                                            
├── Output_Report/                                         # Sample final reports for 10 users in the dataset
│
└── README.md

```

