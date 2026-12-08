import gzip
import math
import os
from dataclasses import dataclass

ROZMIAR = 28 * 28


@dataclass
class Punkt:
    piksele: tuple
    klasa: str = "?"  # "?" = klasa nieznana

    # Liczy odleglosc do innego punktu
    def odleglosc(self, inny):
        return math.dist(self.piksele, inny.piksele)

    def __str__(self):
        wiersze = ["Cyfra: " + self.klasa]
        for w in range(28):
            wiersz = self.piksele[w * 28:(w + 1) * 28]
            wiersze.append("".join("#" if p > 128 else "." for p in wiersz))
        return "\n".join(wiersze)


FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_data")


def wczytaj_obrazki(nazwa, ile):
    with gzip.open(os.path.join(FOLDER, nazwa), "rb") as f:
        naglowek = f.read(16)
        magic = int.from_bytes(naglowek[0:4], "big")
        liczba = int.from_bytes(naglowek[4:8], "big")
        wiersze = int.from_bytes(naglowek[8:12], "big")
        kolumny = int.from_bytes(naglowek[12:16], "big")
        if magic != 2051:
            print("Pomijam", nazwa, "- to nie jest plik z obrazkami MNIST")
            return []
        if wiersze != 28 or kolumny != 28:
            print("Pomijam", nazwa, "- obrazki maja rozmiar",
                  str(wiersze) + "x" + str(kolumny), "zamiast 28x28")
            return []
        ile = min(ile, liczba)
        dane = f.read(ile * ROZMIAR)
    obrazki = []
    for i in range(ile):
        obrazek = dane[i * ROZMIAR:(i + 1) * ROZMIAR]
        if len(obrazek) != ROZMIAR:
            print("Pomijam niepelny obrazek nr", i, "w", nazwa)
            continue
        obrazki.append(tuple(obrazek))
    return obrazki


def wczytaj_etykiety(nazwa, ile):
    with gzip.open(os.path.join(FOLDER, nazwa), "rb") as f:
        naglowek = f.read(8)
        magic = int.from_bytes(naglowek[0:4], "big")
        liczba = int.from_bytes(naglowek[4:8], "big")
        if magic != 2049:
            print("Pomijam", nazwa, "- to nie jest plik z etykietami MNIST")
            return []
        ile = min(ile, liczba)
        return list(f.read(ile))


def zrob_punkty(obrazki, etykiety):
    punkty = []
    for i in range(min(len(obrazki), len(etykiety))):
        punkty.append(Punkt(obrazki[i], str(etykiety[i])))
    return punkty


class KNN:
    def __init__(self, k=3):
        self.k = k
        self.dane = []

    def __str__(self):
        return "KNN(k=" + str(self.k) + ", punkty treningowe: " + str(len(self.dane)) + ")"

    # "Trening" w k-NN to tylko zapamietanie danych treningowych
    def dopasuj(self, dane_treningowe):
        self.dane = dane_treningowe

    # Zwraca k najblizszych sasiadow danego punktu
    def znajdz_sasiadow(self, nowy):
        lista = []
        for punkt in self.dane:
            d = nowy.odleglosc(punkt)
            lista.append([d, punkt])  # [odleglosc, punkt]

        lista.sort(key=lambda para: para[0])  # sortuje po odleglosci
        return lista[:self.k]

    # Wybiera klase, ktora najczesciej wystepuje wsrod sasiadow
    def glosowanie(self, sasiedzi):
        licznik = {}
        for d, punkt in sasiedzi:
            if punkt.klasa in licznik:
                licznik[punkt.klasa] += 1
            else:
                licznik[punkt.klasa] = 1

        najlepsza_klasa = None
        najwiecej = 0
        for klasa in licznik:
            if licznik[klasa] > najwiecej:
                najwiecej = licznik[klasa]
                najlepsza_klasa = klasa
        return najlepsza_klasa

    # Glowna metoda: przewiduje klase nowego punktu
    def klasyfikuj(self, nowy):
        sasiedzi = self.znajdz_sasiadow(nowy)
        return self.glosowanie(sasiedzi)


    def ocen(self, punkty_testowe):
        poprawne = 0
        znane = 0
        bledne = []
        for i, punkt in enumerate(punkty_testowe):
            if punkt.klasa == "?":
                continue
            znane += 1
            wynik = self.klasyfikuj(punkt)
            if wynik == punkt.klasa:
                poprawne += 1
            else:
                bledne.append([i, punkt, wynik])
        return poprawne, znane, bledne


if __name__ == "__main__":
    ILE_TRENINGOWYCH = 5000
    ILE_TESTOWYCH = 200

    dane_treningowe = zrob_punkty(
        wczytaj_obrazki("train-images-idx3-ubyte.gz", ILE_TRENINGOWYCH),
        wczytaj_etykiety("train-labels-idx1-ubyte.gz", ILE_TRENINGOWYCH),
    )
    punkty_testowe = zrob_punkty(
        wczytaj_obrazki("t10k-images-idx3-ubyte.gz", ILE_TESTOWYCH),
        wczytaj_etykiety("t10k-labels-idx1-ubyte.gz", ILE_TESTOWYCH),
    )

    if not dane_treningowe or not punkty_testowe:
        print("Brak poprawnych obrazkow treningowych lub testowych - koncze.")
        raise SystemExit

    model = KNN(k=3)
    model.dopasuj(dane_treningowe)
    print(model)
    poprawne, znane, bledne = model.ocen(punkty_testowe)

    print("Poprawnie sklasyfikowane:", poprawne, "z", znane,
          "(" + str(round(100 * poprawne / znane, 1)) + "%)")

    print()
    print("Zle sklasyfikowane:", len(bledne))
    for i, punkt, wynik in bledne:
        print("  nr", i, "- prawdziwa", punkt.klasa + ", przewidziana", wynik)

    for i, punkt, wynik in bledne:
        print()
        print("Obrazek nr", i, "- przewidziana", wynik)
        print(punkt)
