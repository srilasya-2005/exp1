import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import datetime

class VideoResNetAnalyzer:
    def __init__(self, model_type='resnet50', use_detection=True, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the video analyzer with option for object detection
        """
        self.device = device
        self.use_detection = use_detection
        self.analysis_time = None
        
        # Initialize preprocess for classification mode
        self.preprocess = self._get_preprocess()
        
        if use_detection:
            self.model = self._load_detection_model()
            self.labels = self._get_coco_labels()
            print("Using YOLOv5 object detection model")
        else:
            self.model = self._load_classification_model(model_type)
            self.labels = self._get_imagenet_labels()
            print(f"Using {model_type} classification model")
    
    def _get_imagenet_labels(self):
        """Get ImageNet class labels"""
        try:
            if not os.path.exists('imagenet_classes.txt'):
                print("Downloading ImageNet classes...")
                import urllib.request
                url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
                urllib.request.urlretrieve(url, "imagenet_classes.txt")
            
            with open('imagenet_classes.txt', 'r', encoding='utf-8') as f:
                labels = [line.strip() for line in f.readlines()]
                print(f"Loaded {len(labels)} ImageNet classes")
                return labels
        except Exception as e:
            print(f"Error loading ImageNet classes: {e}")
            return [f"class_{i}" for i in range(1000)]
    
    def _get_coco_labels(self):
        """Get COCO dataset labels for object detection"""
        coco_labels = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
            'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
            'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
            'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
            'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
            'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        print(f"Using COCO dataset with {len(coco_labels)} classes")
        return coco_labels
    
    def _load_classification_model(self, model_type):
        """Load the pre-trained classification model"""
        model_weights = {
            'resnet18': models.ResNet18_Weights.IMAGENET1K_V1,
            'resnet34': models.ResNet34_Weights.IMAGENET1K_V1,
            'resnet50': models.ResNet50_Weights.IMAGENET1K_V2,
            'resnet101': models.ResNet101_Weights.IMAGENET1K_V2,
            'efficientnet_b0': models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        }
        
        if model_type not in model_weights:
            model_type = 'resnet50'
        
        try:
            model = getattr(models, model_type)(weights=model_weights[model_type])
            model = model.to(self.device)
            model.eval()
            print(f"✓ {model_type} model loaded successfully")
            return model
        except Exception as e:
            print(f"Error loading {model_type}: {e}")
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            model = model.to(self.device)
            model.eval()
            return model
    
    def _load_detection_model(self):
        """Load YOLOv5 object detection model"""
        try:
            print("Loading YOLOv5 model...")
            model = torch.hub.load('ultralytics/yolov5', 'yolov5m', pretrained=True)  # Using medium model for better accuracy
            model = model.to(self.device)
            model.conf = 0.3  # Balanced confidence threshold
            model.iou = 0.4   # Slightly lower IoU for better detection
            print("✓ YOLOv5 model loaded successfully")
            return model
        except Exception as e:
            print(f"Error loading YOLOv5: {e}")
            print("Falling back to ResNet50 classification")
            self.use_detection = False
            return self._load_classification_model('resnet50')
    
    def _get_preprocess(self):
        """Get the image preprocessing pipeline"""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def play_video_and_select_roi(self, video_path):
        """
        Play the video and allow user to pause and select ROI with enhanced UI
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video info: {total_frames} frames, {fps:.1f} FPS, {duration:.1f}s duration")
        
        paused = False
        roi_selected = False
        roi = None
        current_frame = None
        
        print("\n🎥 Video Controls:")
        print("   SPACE - Pause/Resume")
        print("   S     - Select ROI when paused") 
        print("   C     - Continue after selection")
        print("   Q     - Quit")
        print("   ←/→   - Seek frames when paused")
        
        cv2.namedWindow('Select ROI - Play Video', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Select ROI - Play Video', 800, 600)
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                
                current_frame = frame.copy()
                display_frame = frame.copy()
                current_frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                # Display info overlay
                cv2.putText(display_frame, f"Frame: {current_frame_num}/{total_frames}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, "SPACE: Pause/Resume", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display_frame, "S: Select ROI | Q: Quit", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if paused:
                cv2.putText(display_frame, "PAUSED - Press S to select ROI", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(display_frame, "←/→: Seek frames | C: Continue", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Show the frame
            cv2.imshow('Select ROI - Play Video', display_frame)
            
            key = cv2.waitKey(25) & 0xFF
            
            if key == ord(' '):  # Space to pause/resume
                paused = not paused
                if paused:
                    print("⏸️  Video paused. Press S to select ROI")
            
            elif paused and key == ord('s'):  # Select ROI
                print("🖱️  Select ROI with mouse, then press SPACE or ENTER to confirm")
                roi = cv2.selectROI("Select Region of Interest", current_frame, showCrosshair=True)
                cv2.destroyWindow("Select Region of Interest")
                
                if roi != (0, 0, 0, 0):
                    roi_selected = True
                    x, y, w, h = roi
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                    cv2.putText(display_frame, "ROI Selected! Press C to continue", (10, 180), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    print(f"✅ ROI selected: {roi} (Width: {w}, Height: {h})")
            
            elif paused and key == ord('c') and roi_selected:  # Continue
                break
            
            elif key == ord('q'):  # Quit
                break
            
            elif paused and key == 81:  # Left arrow - seek backward
                current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                new_pos = max(0, current_pos - 30)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
                print(f"⏪ Seeking to frame {int(new_pos)}")
            
            elif paused and key == 83:  # Right arrow - seek forward
                current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                new_pos = min(total_frames - 1, current_pos + 30)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
                print(f"⏩ Seeking to frame {int(new_pos)}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        if not roi_selected:
            raise ValueError("No ROI was selected")
        
        return roi, current_frame
    
    def analyze_video_roi(self, video_path, roi, output_file=None, frame_interval=30, max_frames=100, confidence_threshold=0.3):
        """
        Analyze the selected ROI in the video with enhanced robustness
        """
        start_time = time.time()
        
        # Create directories for output
        os.makedirs('detected_objects', exist_ok=True)
        os.makedirs('analysis_results', exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        frames_to_analyze = min(max_frames, total_frames // max(1, frame_interval))
        print(f"\n📊 Analysis Parameters:")
        print(f"   Total frames: {total_frames}")
        print(f"   FPS: {fps:.1f}")
        print(f"   Duration: {duration:.1f}s")
        print(f"   Frame interval: {frame_interval}")
        print(f"   Max frames to analyze: {frames_to_analyze}")
        print(f"   Confidence threshold: {confidence_threshold}")
        
        results = []
        frame_count = 0
        analyzed_count = 0
        detection_count = 0
        
        print(f"\n🔍 Analyzing {frames_to_analyze} frames...")
        
        # Progress tracking
        progress_interval = max(1, frames_to_analyze // 10)
        
        while analyzed_count < max_frames and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                x, y, w, h = roi
                
                # Enhanced ROI validation
                if (x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]):
                    if analyzed_count % progress_interval == 0:
                        print(f"⚠️  Frame {frame_count}: ROI out of bounds, skipping")
                    frame_count += 1
                    continue
                
                roi_frame = frame[y:y+h, x:x+w]
                
                if roi_frame.size == 0 or roi_frame.shape[0] < 10 or roi_frame.shape[1] < 10:
                    if analyzed_count % progress_interval == 0:
                        print(f"⚠️  Frame {frame_count}: ROI too small, skipping")
                    frame_count += 1
                    continue
                
                try:
                    # Analyze frame
                    if self.use_detection:
                        result = self.detect_objects(roi_frame, confidence_threshold)
                    else:
                        result = self.classify_frame(roi_frame)
                    
                    # Save results and images
                    if result:
                        detection_count += 1
                        self._save_detected_object(roi_frame, result, frame_count)
                    
                    results.append({
                        'frame_idx': frame_count,
                        'timestamp': frame_count / fps if fps > 0 else 0,
                        'predictions': result,
                        'roi_size': f"{w}x{h}"
                    })
                    
                    # Progress feedback
                    if analyzed_count % progress_interval == 0:
                        if result:
                            top_pred = result[0]
                            print(f"📸 Frame {frame_count}: {top_pred['label']} ({top_pred['confidence']:.3f})")
                        else:
                            print(f"📸 Frame {frame_count}: No objects detected")
                    
                    analyzed_count += 1
                    
                except Exception as e:
                    print(f"❌ Error analyzing frame {frame_count}: {e}")
                    results.append({
                        'frame_idx': frame_count,
                        'timestamp': frame_count / fps if fps > 0 else 0,
                        'predictions': [],
                        'error': str(e)
                    })
                    analyzed_count += 1
            
            frame_count += 1
        
        cap.release()
        self.analysis_time = time.time() - start_time
        
        # Save comprehensive results
        if output_file:
            output_path = f"analysis_results/{output_file}"
            self._save_comprehensive_results(results, output_path, video_path, roi, fps)
        
        return results, detection_count
    
    def _save_detected_object(self, roi_frame, predictions, frame_count):
        """Save the ROI frame with enhanced annotations"""
        display_frame = roi_frame.copy()
        
        for i, pred in enumerate(predictions):
            if 'bbox' in pred:
                x1, y1, x2, y2 = pred['bbox']
                label = pred['label']
                confidence = pred['confidence']
                
                # Draw bounding box
                color = (0, 255, 0)  # Green
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 3)
                
                # Create label text
                label_text = f"{label}: {confidence:.2f}"
                
                # Calculate text size
                font_scale = 0.9
                thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )
                
                # Draw label background
                cv2.rectangle(display_frame, 
                             (x1, y1 - text_height - 10), 
                             (x1 + text_width + 10, y1), 
                             (255, 255, 255), -1)
                
                # Draw label text
                cv2.putText(display_frame, label_text, 
                           (x1 + 5, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                           (0, 0, 0), thickness)
        
        # Save images
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detected_objects/frame_{frame_count:04d}_{timestamp}.jpg"
        cv2.imwrite(filename, display_frame)
    
    def _save_comprehensive_results(self, results, output_file, video_path, roi, fps):
        """Save comprehensive analysis results"""
        # JSON results
        json_data = {
            "analysis_date": datetime.now().isoformat(),
            "video_path": video_path,
            "analysis_time_seconds": self.analysis_time,
            "roi": roi,
            "fps": fps,
            "total_frames_analyzed": len(results),
            "frames_with_detections": sum(1 for r in results if r['predictions']),
            "results": results
        }
        
        with open(output_file.replace('.txt', '.json'), 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # Text results
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("COMPREHENSIVE VIDEO ANALYSIS RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Video: {video_path}\n")
            f.write(f"ROI: {roi}\n")
            f.write(f"Analysis Time: {self.analysis_time:.2f} seconds\n")
            f.write(f"FPS: {fps:.1f}\n")
            f.write(f"Total Frames Analyzed: {len(results)}\n")
            f.write(f"Frames with Detections: {sum(1 for r in results if r['predictions'])}\n\n")
            
            f.write("DETAILED FRAME ANALYSIS:\n")
            f.write("=" * 50 + "\n")
            
            for result in results:
                f.write(f"\nFrame {result['frame_idx']} (Time: {result.get('timestamp', 0):.2f}s):\n")
                if result['predictions']:
                    for i, pred in enumerate(result['predictions']):
                        if 'bbox' in pred:
                            f.write(f"  {i+1}. {pred['label']}: {pred['confidence']:.4f} ")
                            f.write(f"[{pred['bbox'][0]},{pred['bbox'][1]},{pred['bbox'][2]},{pred['bbox'][3]}]\n")
                        else:
                            f.write(f"  {i+1}. {pred['label']}: {pred['confidence']:.4f}\n")
                else:
                    f.write("  No objects detected\n")
    
    def classify_frame(self, frame):
        """Classify a single frame using ResNet"""
        if frame is None or frame.size == 0:
            return []
        
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.shape[0] < 224 or frame.shape[1] < 224:
                frame_rgb = cv2.resize(frame_rgb, (224, 224))
            
            pil_image = Image.fromarray(frame_rgb)
            input_tensor = self.preprocess(pil_image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_batch)
            
            if output is None or output.numel() == 0:
                return []
            
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top5_prob, top5_idx = torch.topk(probabilities, min(5, len(probabilities)))
            
            predictions = []
            for i in range(len(top5_prob)):
                if top5_prob[i] > 0.01:
                    predictions.append({
                        'label': self.labels[top5_idx[i].item()],
                        'confidence': float(top5_prob[i].item())
                    })
            
            return predictions
            
        except Exception as e:
            print(f"Classification error: {e}")
            return []
    
    def detect_objects(self, frame, confidence_threshold=0.3):
        """Detect objects in a frame using YOLOv5 with enhanced robustness"""
        if frame is None or frame.size == 0:
            return []
        
        try:
            # Enhanced preprocessing
            if frame.shape[0] < 64 or frame.shape[1] < 64:
                frame = cv2.resize(frame, (320, 320))
            elif frame.shape[0] > 1000 or frame.shape[1] > 1000:
                frame = cv2.resize(frame, (800, 800))
            
            # Run inference
            results = self.model(frame)
            detections = results.pandas().xyxy[0]
            
            predictions = []
            for _, detection in detections.iterrows():
                if detection['confidence'] >= confidence_threshold:
                    predictions.append({
                        'label': detection['name'],
                        'confidence': float(detection['confidence']),
                        'bbox': [int(detection['xmin']), int(detection['ymin']), 
                                int(detection['xmax']), int(detection['ymax'])]
                    })
            
            predictions.sort(key=lambda x: x['confidence'], reverse=True)
            return predictions[:5]
            
        except Exception as e:
            print(f"Detection error: {e}")
            return []
    
    def show_analysis_summary(self, results, detection_count):
        """Show a comprehensive analysis summary"""
        if not results:
            print("No results to display")
            return
        
        total_frames = len(results)
        detected_frames = sum(1 for r in results if r['predictions'])
        detection_rate = (detected_frames / total_frames) * 100 if total_frames > 0 else 0
        
        print("\n" + "="*60)
        print("📊 COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*60)
        
        # Object statistics
        prediction_counts = {}
        confidence_sum = {}
        
        for result in results:
            if result['predictions']:
                for pred in result['predictions']:
                    label = pred['label']
                    prediction_counts[label] = prediction_counts.get(label, 0) + 1
                    confidence_sum[label] = confidence_sum.get(label, 0) + pred['confidence']
        
        if prediction_counts:
            print(f"\n🎯 DETECTION STATISTICS:")
            print(f"   Total detections: {detection_count}")
            print(f"   Detection rate: {detection_rate:.1f}%")
            print(f"   Unique objects detected: {len(prediction_counts)}")
            
            print(f"\n📈 MOST FREQUENT OBJECTS:")
            sorted_predictions = sorted(prediction_counts.items(), key=lambda x: x[1], reverse=True)
            
            for label, count in sorted_predictions[:10]:
                percentage = (count / total_frames) * 100
                avg_confidence = (confidence_sum[label] / count) if count > 0 else 0
                print(f"   {label:15s}: {count:3d} frames ({percentage:5.1f}%) | Avg confidence: {avg_confidence:.3f}")
        else:
            print("\n❌ No objects detected in any frames")
        
        print(f"\n⏱️  PERFORMANCE METRICS:")
        print(f"   Total frames analyzed: {total_frames}")
        print(f"   Frames with detections: {detected_frames}")
        print(f"   Analysis time: {self.analysis_time:.2f} seconds")
        if total_frames > 0:
            print(f"   Speed: {total_frames/self.analysis_time:.1f} FPS")
        
        print(f"\n💾 OUTPUT:")
        print(f"   Results saved to: analysis_results/")
        print(f"   Detected objects saved to: detected_objects/")
        print(f"   JSON report generated with comprehensive data")

def main():
    print("🎥 ENHANCED VIDEO OBJECT ANALYSIS TOOL")
    print("=" * 50)
    
    # Enhanced user input
    use_detection = input("Use object detection? (Y/n, recommended): ").lower().strip()
    use_detection = use_detection != 'n'
    
    if use_detection:
        analyzer = VideoResNetAnalyzer(use_detection=True)
        print("🔍 Using YOLOv5 object detection model")
    else:
        analyzer = VideoResNetAnalyzer(use_detection=False)
        print("🔍 Using ResNet50 classification model")
    
    video_path = "Video.mp4"
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file '{video_path}' not found!")
        print("Please make sure the video file exists in the current directory.")
        return
    
    try:
        print(f"\n🎬 Playing video: {video_path}")
        roi, paused_frame = analyzer.play_video_and_select_roi(video_path)
        
        print(f"\n🚀 Starting analysis with selected ROI: {roi}")
        results, detection_count = analyzer.analyze_video_roi(
            video_path=video_path,
            roi=roi,
            output_file="video_analysis_report.txt",
            frame_interval=30,
            max_frames=100,
            confidence_threshold=0.3
        )
        
        analyzer.show_analysis_summary(results, detection_count)
        print(f"\n✅ Analysis complete! Check the 'analysis_results' and 'detected_objects' folders.")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()