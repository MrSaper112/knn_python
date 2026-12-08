import unittest

from knn import KNN, Punkt, wczytaj_etykiety, wczytaj_obrazki


class TestWczytywanie(unittest.TestCase):
    def test_obrazki_maja_784_piksele(self):
        obrazki = wczytaj_obrazki("t10k-images-idx3-ubyte.gz", 5)
        self.assertEqual(len(obrazki), 5)
        self.assertEqual(len(obrazki[0]), 784)

    def test_etykiety_to_cyfry(self):
        etykiety = wczytaj_etykiety("train-labels-idx1-ubyte.gz", 5)
        self.assertEqual(etykiety, [5, 0, 4, 1, 9])

    def test_zly_plik_jest_pomijany(self):
        self.assertEqual(wczytaj_obrazki("train-labels-idx1-ubyte.gz", 5), [])


class TestKNN(unittest.TestCase):
    def setUp(self):
        self.model = KNN(k=3)
        self.model.dopasuj([
            Punkt((0, 0), "A"), Punkt((1, 0), "A"), Punkt((0, 1), "A"),
            Punkt((9, 9), "B"), Punkt((8, 9), "B"), Punkt((9, 8), "B"),
        ])

    def test_klasyfikuje_do_najblizszej_grupy(self):
        self.assertEqual(self.model.klasyfikuj(Punkt((1, 1))), "A")
        self.assertEqual(self.model.klasyfikuj(Punkt((8, 8))), "B")

    def test_zwraca_k_sasiadow(self):
        sasiedzi = self.model.znajdz_sasiadow(Punkt((0, 0)))
        self.assertEqual(len(sasiedzi), 3)
        self.assertEqual(sasiedzi[0][0], 0)


if __name__ == "__main__":
    unittest.main()
