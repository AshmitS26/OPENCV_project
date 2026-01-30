import cv2
import numpy as np
import matplotlib.pyplot as plt



tf,ts=0,0
x_points = []
y_points = []
window=7
prev_cx = None
prev_cy = None
vx_list = []
vy_list = []
speed_list = []
time_list = []
t = 0.0
detected=False


cap=cv2.VideoCapture("VID-20260116-WA0033.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
recording = cv2.VideoWriter("tracked_output.mp4", fourcc, fps, (width, height))

dt=1/fps

while True:
    ret ,frame=cap.read()
    
    if not ret:
        break
    
    tf=tf+1
    ts=1
   
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([95, 255, 255])
    kernel = np.ones((3,3), np.uint8)
   
    hsvimage=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsvimage, lower_green, upper_green)
    mask = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
       c = max(contours, key=cv2.contourArea)
       if cv2.contourArea(c) > 500:
           x,y,w,h = cv2.boundingRect(c)
           cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),3)
           M = cv2.moments(c)
           cx = int(M["m10"]/M["m00"])
           cy = int(M["m01"]/M["m00"])
           x_points.append(cx)
           y_points.append(cy)
           detected=True


    recording.write(frame)
    cv2.imshow("Tracking Video:", frame)

    if cv2.waitKey(2) & 0xFF == ord('q'):
        print("you quitted before completion")
        break
    if detected:
      if prev_cx is not None and prev_cy is not None:
          vx = (cx - prev_cx) / dt
          vy = (cy - prev_cy) / dt
          speed = np.sqrt(vx*vx + vy*vy)

          vx_list.append(vx)
          vy_list.append(vy)
          speed_list.append(speed)
          time_list.append(t)
      prev_cx = cx
      prev_cy = cy
      t += dt

    
cap.release()
cv2.destroyAllWindows()
recording.release()


if ts>=1:
   b="Yes"
else :
   b="NULL"
   
print(f"Total Frames Processed: {tf}")
print(f"Tracking Successful: {b}")


kernel = np.ones(window) / window

x_smooth = np.convolve(x_points, kernel, mode='valid')
y_smooth = np.convolve(y_points, kernel, mode='valid')

plt.figure()
plt.xlabel("X coordinate (pixels)")
plt.ylabel("Y coordinate (pixels)")
plt.plot(x_smooth, y_smooth, 'r-', linewidth=2, label="Smoothed Trajectory")
plt.gca().invert_yaxis()
plt.savefig("trajectory_plot.png")



kernel = np.ones(window) / window
speed_smooth = np.convolve(speed_list, kernel, mode='valid')
time_smooth = time_list[:len(speed_smooth)]



plt.figure()
plt.plot(time_smooth, speed_smooth, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Speed (pixels/s)")

plt.savefig("velocity_plot.png")

