# Gesture Control System for a Robot

My bachelor project at the German International University (GIU). The system reads hand gestures from a live camera feed and turns them into commands that control a robot, so a person can drive it with no controller or keyboard.

> **Status:** in progress

<!-- Add a short GIF or video of the robot responding to a gesture here -->

## The problem

Gesture control only feels natural when it is **fast** and **reliable** at the same time, and these two goals pull against each other:

- **Latency:** the robot should react almost instantly after a gesture.
- **Reliability:** it must not act on accidental hand movements, and it must cope with frames where the hand is not detected.

Waiting longer to confirm a gesture makes it more reliable but slower. Most of the work in this project goes into finding the right balance.

## How it works

1. **Capture:** read frames from the camera in real time.
2. **Detect:** find the hand and its key points in each frame.
3. **Recognize:** classify the hand pose or movement as one of the supported gestures.
4. **Filter:** separate intentional gestures from unintentional ones and ignore frames where the hand is lost.
5. **Command:** map each confirmed gesture to a robot command and send it.

## Supported gestures

| Gesture | Robot command |
| --- | --- |
| _e.g. open palm_ | _e.g. stop_ |
| _e.g. point forward_ | _e.g. move forward_ |
| ... | ... |

## Tech stack

<!-- Fill in what you actually use -->
- Language: ...
- Hand detection / computer vision: ...
- Robot / communication: ...

## Running it

```bash
# Fill in the real steps, for example:
git clone <this repo>
cd gesture-control-robot
pip install -r requirements.txt
python main.py
```

## Roadmap

- [ ] Improve recognition when the hand is partly hidden or out of frame
- [ ] Reduce the delay between a gesture and the robot's reaction
- [ ] Add more gestures

## Author

**Khaled Walid Fouad**, Computer Science (Media Informatics), German International University
[LinkedIn](https://www.linkedin.com/in/khaled-walid-1817b83a7/) · [GitHub](https://github.com/MeVahh)
