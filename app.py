# -*- coding: utf-8 -*-
from ultralytics import YOLO
import cv2
import os
import datetime

# --- تنظیمات اولیه ---
# مسیر فایل مدل YOLOv8n.pt
# اگر فایل در مسیر پیش‌فرض نیست، مسیر کامل آن را اینجا قرار دهید.
MODEL_PATH = 'yolov8n.pt'

# ورودی: می‌توانید مسیر یک عکس، ویدئو، یا '0' برای وب‌کم را بدهید.
INPUT_SOURCE = '0'  # یا 'path/to/your/image.jpg' یا 'path/to/your/video.mp4'

# تنظیمات خروجی
OUTPUT_DIR = 'runs/detect'  # پوشه برای ذخیره نتایج
SAVE_RESULTS = False        # آیا نتایج (عکس/ویدئو) ذخیره شود؟
SHOW_PREDICTIONS = True    # آیا پنجره نمایش نتایج باز شود؟

# تنظیمات مدل
CONFIDENCE_THRESHOLD = 0.4  # حداقل اطمینان برای نمایش یک تشخیص
IOU_THRESHOLD = 0.5         # آستانه IoU برای حذف تشخیص‌های تکراری (Non-Maximum Suppression)

# --- بارگذاری مدل ---
try:
    model = YOLO(MODEL_PATH)
    print(f"مدل {MODEL_PATH} با موفقیت بارگذاری شد.")
    print(f"تنظیمات مدل: {model.model.names}") # نمایش نام کلاس‌های قابل تشخیص

except Exception as e:
    print(f"خطا در بارگذاری مدل: {e}")
    print("لطفاً مطمئن شوید که فایل 'yolov8n.pt' در مسیر صحیح قرار دارد یا قابل دانلود است.")
    exit()

# --- آماده‌سازی خروجی ---
if SAVE_RESULTS:
    # ایجاد نام منحصر به فرد برای پوشه خروجی بر اساس تاریخ و زمان
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"predict_{timestamp}")
    os.makedirs(output_path, exist_ok=True)
    print(f"نتایج در پوشه زیر ذخیره خواهند شد: {output_path}")

# --- پردازش ورودی ---
is_webcam = INPUT_SOURCE == '0'
cap = None
img_proc = None

if is_webcam:
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("خطا: قادر به دسترسی به وب‌کم نیستم.")
        exit()
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"وب‌کم فعال شد: {frame_width}x{frame_height} @ {fps:.2f} FPS")
else:
    # بررسی وجود فایل ورودی
    if not os.path.exists(INPUT_SOURCE):
        print(f"خطا: فایل ورودی '{INPUT_SOURCE}' یافت نشد.")
        exit()
    cap = cv2.VideoCapture(INPUT_SOURCE)
    if not cap.isOpened():
        print(f"خطا: قادر به باز کردن فایل ویدئویی '{INPUT_SOURCE}' نیستم.")
        exit()
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"فایل ویدئویی '{INPUT_SOURCE}' بارگذاری شد: {frame_width}x{frame_height} @ {fps:.2f} FPS")

# تنظیمات VideoWriter برای ذخیره ویدئو (در صورت نیاز)
out_video = None
if SAVE_RESULTS and not is_webcam and INPUT_SOURCE.lower().endswith(('.mp4', '.avi', '.mov')):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # یا 'XVID' برای AVI
    out_video = cv2.VideoWriter(os.path.join(output_path, 'output.mp4'), fourcc, fps, (frame_width, frame_height))

# --- حلقه پردازش فریم‌ها ---
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("پایان ویدئو یا خطای خواندن فریم.")
        break

    frame_count += 1

    # --- اجرای تشخیص روی فریم ---
    # model.predict می‌تواند یک یا چند فریم را بگیرد.
    # پارامترهای مهم:
    #   source: فریم یا لیست فریم‌ها
    #   conf: حداقل اطمینان (confidence threshold)
    #   iou: آستانه IoU برای NMS
    #   save: آیا نتایج را در پوشه خروجی ذخیره کند؟ (اگر True باشد، خودش نام‌گذاری می‌کند)
    #   show: آیا نتایج را در پنجره نمایش دهد؟
    #   stream: اگر True باشد، پردازش را به صورت جریانی انجام می‌دهد (بهینه برای ویدئو)
    results_list = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        save=False,  # ما خودمان مدیریت ذخیره را انجام می‌دهیم
        show=False,  # ما خودمان مدیریت نمایش را انجام می‌دهیم
        stream=True  # برای پردازش بهینه ویدئو
    )

    # پردازش نتایج هر فریم (چون stream=True است، نتایج به صورت generator برمی‌گردد)
    for result in results_list:
        # 'result.plot()' فریم را با کادرهای تشخیص ترسیم شده برمی‌گرداند
        annotated_frame = result.plot()

        # ذخیره فریم با تشخیص‌ها (در صورت فعال بودن)
        if SAVE_RESULTS:
            # اگر ورودی عکس بود، فقط یک بار ذخیره می‌شود
            if not is_webcam and INPUT_SOURCE.lower().endswith(('.jpg', '.jpeg', '.png')):
                save_filename = os.path.join(output_path, f"detected_{os.path.basename(INPUT_SOURCE)}")
                cv2.imwrite(save_filename, annotated_frame)
                print(f"تصویر تشخیص داده شده در {save_filename} ذخیره شد.")
            # اگر ورودی ویدئو یا وب‌کم بود، فریم‌ها را ذخیره می‌کنیم
            elif out_video:
                 out_video.write(annotated_frame)
            # برای وب‌کم، اگر بخواهیم هر فریم را ذخیره کنیم، باید نام‌گذاری کنیم
            elif is_webcam:
                 save_filename = os.path.join(output_path, f"frame_{frame_count:06d}.jpg")
                 cv2.imwrite(save_filename, annotated_frame)
                 # اگر میخواهید فقط چند فریم اول ذخیره شود، می توانید شرط بگذارید
                 # if frame_count % 10 == 0: # ذخیره هر 10 فریم
                 #     cv2.imwrite(save_filename, annotated_frame)


        # نمایش فریم با تشخیص‌ها (در صورت فعال بودن)
        if SHOW_PREDICTIONS:
            cv2.imshow("YOLOv8 Object Detection", annotated_frame)

        # خروج از حلقه با فشار دادن کلید 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("پردازش با دستور کاربر متوقف شد.")
            break

    # اگر کلید 'q' فشار داده شد، حلقه اصلی باید متوقف شود
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# --- آزادسازی منابع ---
print("آزاد سازی منابع...")
if cap is not None:
    cap.release()
if out_video is not None:
    out_video.release()
if SHOW_PREDICTIONS:
    cv2.destroyAllWindows()

print("پردازش به پایان رسید.")
