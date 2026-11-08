# Frequenzbasierte Strukturerkennung in AI-generierten Bildern, eine vergleichende Analyse aktueller Bildgenerierungsmodelle

- Diese Dokumentation wird laufend angepasst

FH Betreung: DI Dr Müslüm Atas

## Problem

AI-generierte Bilder tauchen zunehmend auf Plattformen im Bereich “nicht AI-generiert” auf. Bei neueren Modellen wie GPT Image 2 sind diese visuell kaum noch von echten Fotos zu unterscheiden. Es fehlt eine systematische Untersuchung, ob sich aktuelle Modelle anhand ihrer Frequenzartefakte erkennen und voneinander unterscheiden lassen.

## Zielgruppe

Stock-Plattformen (z.B. Adobe Stock), Content-Reviewer, Forscher im Bereich Image Forensics.

## Erwartetes Ergebnis

Eine Python-Pipeline die per Frequenzanalyse Muster aus Bildern verschiedener AI-Modelle (zB. GPT Image 2, Stable Diffusion 1.5, Midjourney) extrahiert, visualisiert und vergleicht. Zwei Analysemethoden werden verglichen (FFT und DCT). Dokumentierte Aussage ob modellspezifische Muster einordbar sind.
