import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    nazwa_pliku = 'lemon.jpg'
    
    obraz_oryginalny = cv2.imread(nazwa_pliku)
    
    if obraz_oryginalny is None:
        print(f"Błąd: Nie można wczytać obrazu z pliku: {nazwa_pliku}")
        print("Upewnij się, że plik istnieje w tym samym folderze co skrypt.")
        return

    print(f"Wymiary oryginalne: {obraz_oryginalny.shape}")

    obraz_rgb = cv2.cvtColor(obraz_oryginalny, cv2.COLOR_BGR2RGB)
    

    docelowa_szerokosc = 20
    docelowa_wysokosc = 16
    nowe_wymiary = (docelowa_szerokosc, docelowa_wysokosc)
    
    obraz_zmniejszony = cv2.resize(obraz_oryginalny, nowe_wymiary, interpolation=cv2.INTER_AREA)
    
    print(f"Wymiary po zmniejszeniu (H, W): {obraz_zmniejszony.shape}")
    
    obraz_szary = cv2.cvtColor(obraz_zmniejszony, cv2.COLOR_BGR2GRAY)
    
    obraz_wynikowy = cv2.rotate(obraz_szary, cv2.ROTATE_90_CLOCKWISE)
    
    print(f"Wymiary końcowe (po obrocie H, W): {obraz_wynikowy.shape}")

    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(obraz_rgb)
    plt.title(f"Oryginał (RGB)\n{obraz_oryginalny.shape}")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(obraz_wynikowy, cmap='gray')
    plt.title(f"Wynik (Szary, {docelowa_szerokosc}x{docelowa_wysokosc}px, Obrót 90°)\n{obraz_wynikowy.shape}")
    plt.axis('off')
    
    plt.suptitle("Przetwarzanie obrazu - Krok po kroku")
    plt.tight_layout()
    plt.show()
    
    np.set_printoptions(threshold=np.inf)
    
    print("\n--- macierz obrazu wynikowego ---")
    print(obraz_wynikowy)
    print("--------------------------------------------------")

if __name__ == "__main__":
    main()