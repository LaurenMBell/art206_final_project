import cv2
import re
import random
import time

# word generator function (Markov chain)
def readin(infile):
    prev_word = None
    # ignore the 'gpt', I wrote this part as a simpler program during a previous class
    # that explained chatgpt as a fancy random word generator (which isn't wrong)
    gpt = {} # anyway thats why this variable is called gpt lol
    with open(infile) as file:
        for line in file.readlines():
            line = line.strip("\n")
            for word in re.split(r"\W+", line):
                word = word.lower()
                if word != "" and not word.isnumeric():
                    if prev_word in gpt:
                        if word in gpt[prev_word]:
                            gpt[prev_word][word] += 1
                        else:
                            gpt[prev_word][word] = 1
                    else:
                        gpt[prev_word] = {word: 1}
                    prev_word = word
    return gpt

# similar reasoning applies for this function bing called 'training'
def training():
    gpt = {}
    # books i could find text files for
    files = ["texts/dictionary.txt", "texts/the_illiad.txt", "texts/odyssey.txt", "texts/bible.txt", "texts/little_women.txt"]
    for f in files:
        gpt.update(readin(f))

    return gpt

# weight words to reflect how often they appear in the books
def weighted_random_choice(word_dict):
    total = sum(word_dict.values())
    rand_val = random.uniform(0, total)
    cumulative = 0
    for word, weight in word_dict.items():
        cumulative += weight
        if rand_val <= cumulative:
            return word
    return list(word_dict.keys())[0]

# select a random word from the dictionary of words and their weights
def get_random_word(gpt, current_word):
    if current_word in gpt and gpt[current_word]:
        return weighted_random_choice(gpt[current_word])
    else:
        return random.choice(list(gpt.keys()))

def main():

    #print("begin")
    gpt = training()
    current_word = random.choice(list(gpt.keys()))
    
    # load cascades
    cascades_path = cv2.data.haarcascades
    
    cascades = {
        # I honestly just wanted as many as possible
        'face': cv2.CascadeClassifier(cascades_path + 'haarcascade_frontalface_default.xml'),
        'eye': cv2.CascadeClassifier(cascades_path + 'haarcascade_eye.xml'),
        'eye_tree': cv2.CascadeClassifier(cascades_path + 'haarcascade_eye_tree_eyeglasses.xml'),
        'smile': cv2.CascadeClassifier(cascades_path + 'haarcascade_smile.xml'),
        'profile_face': cv2.CascadeClassifier(cascades_path + 'haarcascade_profileface.xml'),
        'full_body': cv2.CascadeClassifier(cascades_path + 'haarcascade_fullbody.xml'),
        'upper_body': cv2.CascadeClassifier(cascades_path + 'haarcascade_upperbody.xml'),
        'lower_body': cv2.CascadeClassifier(cascades_path + 'haarcascade_lowerbody.xml'),
    }
    
    # colors for each section and shape
    colors = {
        'face': (0, 255, 0), # green       
        'eye': (255, 0, 0), # blue       
        'eye_tree': (255, 100, 0), # light blue
        'smile': (0, 255, 255), # yellow
        'profile_face': (0, 200, 0), # dark green
        'full_body': (255, 0, 255), # magenta
        'upper_body': (128, 0, 255), # purple
        'lower_body': (0, 128, 255), # orange
    }
    
    # open webcam and give it a chance to load
    cap = cv2.VideoCapture(1)
    time.sleep(2)   
    
    # timing variables for word changes and flickering
    last_word_update = time.time()
    word_update_interval = 1.0
    
    # store labels for detected features
    feature_labels = {}
    
    # FLOATING OBJECTS
    num_random_squares = 15 
    random_squares = []
    random_labels = []
    last_random_update = time.time()
    random_update_interval = 1.0  
    
    # flickering squares
    num_small_squares = 30 
    small_squares = []
    last_small_update = time.time()
    small_update_interval = 0.15 
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        frame_height, frame_width = frame.shape[:2]
    
        current_time = time.time() # update word every second
        # clear lables for features
        if current_time - last_word_update >= word_update_interval:
            feature_labels = {}  
            last_word_update = current_time
        
        # update labels 
        if current_time - last_random_update >= random_update_interval:
            random_squares = []
            random_labels = []
            for _ in range(num_random_squares):
                # square positioning
                x = random.randint(0, frame_width - 100)
                y = random.randint(0, frame_height - 100)
                size = random.randint(20, 80)
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                random_squares.append((x, y, size, color))
                
                # label positioning 
                label_x = random.randint(0, frame_width - 100)
                label_y = random.randint(20, frame_height - 20)
                current_word = get_random_word(gpt, current_word)
                label_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                random_labels.append((current_word, label_x, label_y, label_color))
            
            last_random_update = current_time
        
        # filled squares 
        if current_time - last_small_update >= small_update_interval:
            small_squares = []
            for _ in range(num_small_squares):
                x = random.randint(0, frame_width - 30)
                y = random.randint(0, frame_height - 30)
                size = random.randint(5, 25)
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                small_squares.append((x, y, size, color))
            
            last_small_update = current_time
        
        # feature detection conversion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # DRAW OBJECTS: empty squares, filled squares, and random labels
        for (x, y, size, color) in small_squares:
            if random.random() > 0.5: 
                cv2.rectangle(frame, (x, y), (x + size, y + size), color, -1) 
        for (x, y, size, color) in random_squares:
            if random.random() > 0.4: 
                cv2.rectangle(frame, (x, y), (x + size, y + size), color, 2)
        for (word, x, y, color) in random_labels:
            if random.random() > 0.3:
                cv2.putText(frame, word, (x, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # body detection
        for body_type in ['full_body', 'upper_body', 'lower_body']:
            if body_type in cascades:
                detections = cascades[body_type].detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
                )
                for i, (x, y, w, h) in enumerate(detections):
                    if random.random() > 0.3:
                        key = f"{body_type}_{i}"
                        if key not in feature_labels:
                            current_word = get_random_word(gpt, current_word)
                            feature_labels[key] = current_word
                        
                        cv2.rectangle(frame, (x, y), (x + w, y + h), colors[body_type], 2)
                        cv2.putText(frame, feature_labels[key], (x, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors[body_type], 2)
        
        # face detection
        faces = cascades['face'].detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        profile_faces = cascades['profile_face'].detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        # process frontal faces
        for i, (x, y, w, h) in enumerate(faces):
            if random.random() > 0.3: 
                key = f"face_{i}"
                if key not in feature_labels:
                    current_word = get_random_word(gpt, current_word)
                    feature_labels[key] = current_word
            
                cv2.rectangle(frame, (x, y), (x + w, y + h), colors['face'], 2)
                
                cv2.putText(frame, feature_labels[key], (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors['face'], 2)
            
            # detect eyes within face
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            
            # detect eyes anywhere
            eyes = cascades['eye'].detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
            for j, (ex, ey, ew, eh) in enumerate(eyes):
                if random.random() > 0.3:
                    key = f"eye_{i}_{j}"
                    if key not in feature_labels:
                        current_word = get_random_word(gpt, current_word)
                        feature_labels[key] = current_word
                    
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), colors['eye'], 2)
                    cv2.putText(roi_color, feature_labels[key], (ex, ey - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['eye'], 1)
            
            # eye tree
            eyes_tree = cascades['eye_tree'].detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
            for j, (ex, ey, ew, eh) in enumerate(eyes_tree):
                if random.random() > 0.4: 
                    key = f"eye_tree_{i}_{j}"
                    if key not in feature_labels:
                        current_word = get_random_word(gpt, current_word)
                        feature_labels[key] = current_word
                    
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), colors['eye_tree'], 1)
                    cv2.putText(roi_color, feature_labels[key], (ex, ey - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors['eye_tree'], 1)
            
            # detect smile within face
            smiles = cascades['smile'].detectMultiScale(roi_gray, scaleFactor=1.8, minNeighbors=20, minSize=(25, 25))
            for j, (sx, sy, sw, sh) in enumerate(smiles):
                if random.random() > 0.3:
                    key = f"smile_{i}_{j}"
                    if key not in feature_labels:
                        current_word = get_random_word(gpt, current_word)
                        feature_labels[key] = current_word
                    
                    cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), colors['smile'], 2)
                    cv2.putText(roi_color, feature_labels[key], (sx, sy - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['smile'], 1)
        
        # process profile faces
        for i, (x, y, w, h) in enumerate(profile_faces):
            if random.random() > 0.3:
                key = f"profile_face_{i}"
                if key not in feature_labels:
                    current_word = get_random_word(gpt, current_word)
                    feature_labels[key] = current_word
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), colors['profile_face'], 2)
                cv2.putText(frame, feature_labels[key], (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors['profile_face'], 2)
        
        # show the program fame
        cv2.imshow('Art 206 Final Project', frame)
        
        # exit 
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()