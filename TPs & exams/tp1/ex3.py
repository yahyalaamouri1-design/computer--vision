
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# EXERCICE 3 : Acquisition et Prétraitement
# ==========================================
img = cv2.imread('image.jpg')

if img is None:
    print("Erreur : image non trouvée. Place une 'image.jpg' dans le dossier.")
else:
    # 2. Convertir en niveaux de gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 3. Appliquer un filtre Gaussien
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    # 4. Redimensionner l'image en 320x240
    resized = cv2.resize(blur, (320, 240))
    # 5. Sauvegarder l'image prétraitée
    cv2.imwrite('ex3_resultat.jpg', resized)
    print("Exercice 3 terminé : 'ex3_resultat.jpg' sauvegardée.")

    # ==========================================
    # EXERCICE 4 : Représentation et description
    # ==========================================
    # 3. Détecter les contours
    edges = cv2.Canny(gray, 100, 200)
    cv2.imwrite('ex4_contours.jpg', edges)

    # 4. Calculer l'histogramme
    plt.hist(gray.ravel(), 256, [0,256])
    plt.title("Histogramme")
    plt.savefig('ex4_histogramme.png')
    plt.clf() # Nettoyer le graphique

    # 5. Détecter des points clés locaux (ORB)
    orb = cv2.ORB_create()
    kp, des = orb.detectAndCompute(gray, None)
    img_kp = cv2.drawKeypoints(gray, kp, None, color=(0,255,0))
    cv2.imwrite('ex4_orb.jpg', img_kp)

    # 6a. Appliquer Fourier
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
    cv2.imwrite('ex4_fourier.jpg', magnitude_spectrum)

    # 6b. Appliquer filtrage Gabor
    gabor_kernel = cv2.getGaborKernel((21, 21), 8.0, np.pi/4, 10.0, 0.5, 0, ktype=cv2.CV_32F)
    filtered_gabor = cv2.filter2D(gray, cv2.CV_8UC3, gabor_kernel)
    cv2.imwrite('ex4_gabor.jpg', filtered_gabor)
    
    print("Exercice 4 terminé : Toutes les images ont été sauvegardées.")