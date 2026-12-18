## Abstract

**Hunting in Packs: Pressing Strategies in the Final Third**

#### Introduction

This study looks for ways to measure the most effective ways to apply pressure high up the pitch (in the attacking third). Dynamic event tags and pressing-intensity workflows already exist, but the approaches I found were either cross-sectional (a single moment in time) or dynamic yet hard to tie to a specific pressing situation. This project aims to close that gap.

It builds on the graph neural network work of Joris Bekkers (unravelsports) to create a probability score for a press. The aim is to help coaches, video analysts and other analysts identify pressing situations, and situations that could have gone better. As the modern game speeds up and the number of matches played grows, it becomes more important to judge when pressing makes sense. Knowing that pressing efforts are well spent is a psychological benefit for players, and fewer wasted high-intensity runs also helps with injury prevention.

The code provides a way to quickly identify high-quality pressing situations, predict their probability of success from previously trained data, and visualise what happened in the sequence. It combines a purpose-built ETL process with the machine learning approach published by Joris Bekkers, giving a fast way to find the pressure situations a team should review to increase its chances of winning the ball back.

The specific objectives are to evaluate with neural networks when pressing strategies worked and, based on a training dataset, to evaluate when our team should have won the ball back.

#### Methods

This model is based on two workflows:

1. An ETL process that identifies pressure situations in the final third using SkillCorner dynamic events data.
2. A machine learning (neural network) process that scores the relative probability that a pressing situation leads to a ball win.

The output of step 1 is joined to the tracking data from the same match, which identifies wins resulting from pressure, pressure in general, and other game situations.

Given that there are 20 games with tracking data in this competition, instead of trying to build the perfect model I wanted to create good infrastructure that can be scaled.

The analysis uses open-source SkillCorner data. This means different teams appear in the training dataset, whereas ideally a single team would be analysed so the model could learn that team's tendencies. The results nevertheless demonstrate the approach.

#### Results

I built a workflow that quickly identifies valuable pressing situations for coaching staff, video analysts and others to review. It is a prototype, but it speeds up the post-match analysis process.


#### Videos

**Video 1: Demonstration of Pressure Leading to Win**

https://github.com/user-attachments/assets/37518eb3-21ff-4c1b-9a9c-f81a7766345a

**Video 2: Demonstration of the Highest Ranked Non Win Pressure situation Identifyied by the Machin Learning Model**

https://github.com/user-attachments/assets/b6d84699-0738-4905-810f-1c50a572c882

#### Conclusion

The workflow can be a starting point for many further analyses and gives a fast, modifiable way to process this data. In my opinion it can be used to target specific teams and see how susceptible they are to pressing, and to analyse a single team over a season to see how it can win back more of the ball.

I want to thank SkillCorner for making this data available. It was a pleasure to work with.

#### How to run

1. clone the main branch
2. run pip install -f requirements.txt
3. open submission.ipynb and run all cells

#### Explanation Video

Found in main branch called analytics cup 2.0 sub.mp4



