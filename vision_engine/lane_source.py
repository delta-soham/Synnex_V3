import cv2
import yt_dlp

class LaneSource:
    def __init__(self, source_type, source_path_or_url):
        """
        Initializes a video source.
        
        :param source_type: 'webcam', 'file', or 'youtube'
        :param source_path_or_url: e.g., 0 for webcam, 'video.mp4' for file, 'https://youtube.com/...' for youtube
        """
        self.source_type = source_type
        self.source_path_or_url = source_path_or_url
        self.cap = None
        self._initialize_capture()

    def _initialize_capture(self):
        if self.source_type == 'webcam':
            self.cap = cv2.VideoCapture(int(self.source_path_or_url))
        elif self.source_type == 'file':
            self.cap = cv2.VideoCapture(self.source_path_or_url)
        elif self.source_type == 'youtube':
            stream_url = self._get_youtube_stream_url(self.source_path_or_url)
            if stream_url:
                self.cap = cv2.VideoCapture(stream_url)
            else:
                raise ValueError(f"Could not extract stream URL for {self.source_path_or_url}")
        else:
            raise ValueError(f"Unknown source type: {self.source_type}")

    def _get_youtube_stream_url(self, youtube_url):
        ydl_opts = {"format": "best[ext=mp4]", "quiet": True}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                return info.get("url", None)
        except Exception as e:
            print(f"Error fetching YouTube URL: {e}")
            return None

    def read_frame(self):
        if not self.cap or not self.cap.isOpened():
            return False, None
        
        ret, frame = self.cap.read()
        
        # Loop video file for demo purposes
        if not ret and self.source_type == 'file':
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            
        return ret, frame

    def release(self):
        if self.cap:
            self.cap.release()
