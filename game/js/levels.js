// Bölüm tanımları. x: soldan uzaklık (px). Zemin y=400'dedir.
//   gap(x, genişlik)        zeminde boşluk
//   spike(x, adet)          diken (her biri 24 px)
//   saw(x, menzil, hız)     yukarı-aşağı hareket eden testere
//   enemy(x, menzil, hız)   ileri-geri yürüyen düşman
//   mover(x, menzil, hız)   boşluğun üstünde yatay giden platform
//   shield(x)               bir çarpmayı engelleyen güç
// "min": öğe yalnızca difficulty bu değere ulaşınca çıkar (düşman/engel sayısı).
(function () {
  const gap = (x, w) => ({ type: 'gap', x, w });
  const spike = (x, n, min) => ({ type: 'spike', x, n, min });
  const saw = (x, range, speed, min) => ({ type: 'saw', x, range, speed, min });
  const enemy = (x, range, speed, min) => ({ type: 'enemy', x, range, speed, min });
  const mover = (x, range, speed) => ({ type: 'mover', x, range, speed });
  const shield = x => ({ type: 'shield', x });

  window.LEVELS = [
    { name: 'İlk adımlar', width: 2600, items: [
      gap(600, 80), spike(1000, 1), gap(1400, 90), spike(1850, 2), gap(2200, 90),
      spike(2400, 1, 1.2)
    ] },
    { name: 'Dikenli yol', width: 3000, items: [
      spike(500, 2), gap(850, 100), spike(1200, 2), spike(1500, 1, 0.85), gap(1800, 110),
      enemy(2250, 100, 60), spike(2650, 2, 1.2)
    ] },
    { name: 'Devriye', width: 5000, items: [
      enemy(600, 100, 70), gap(950, 110), enemy(1400, 110, 80), spike(1800, 3),
      gap(2150, 120), enemy(2600, 100, 90, 0.85), saw(3000, 110, 90), spike(3350, 2),
      enemy(3750, 120, 90), gap(4100, 120), enemy(4500, 60, 80, 1.2)
    ] },
    { name: 'Testereler', width: 5200, items: [
      saw(600, 110, 90), shield(850), gap(1100, 120), saw(1500, 120, 110), spike(1850, 2),
      saw(2250, 110, 100, 0.85), gap(2600, 120), saw(3000, 100, 120, 1.2), enemy(3400, 100, 90),
      saw(3800, 120, 120), spike(4150, 2), gap(4450, 130), saw(4800, 110, 130)
    ] },
    { name: 'Uçurum', width: 5300, items: [
      gap(500, 130), gap(850, 130), mover(1250, 300, 80), spike(1900, 2), gap(2200, 140),
      spike(2500, 1, 1.2), enemy(2650, 100, 90), mover(3000, 260, 90), spike(3500, 2),
      gap(3800, 150), enemy(4250, 100, 100), gap(4600, 140), spike(4950, 3)
    ] },
    { name: 'Karmaşa', width: 5600, items: [
      spike(500, 3), saw(850, 120, 120), gap(1150, 130), enemy(1600, 110, 100),
      shield(1850), mover(2050, 320, 100), saw(2700, 110, 130, 0.85), gap(3000, 140),
      spike(3400, 3), enemy(3700, 70, 90, 1.2), saw(4100, 120, 140), gap(4400, 150),
      enemy(4850, 100, 110), spike(5200, 2)
    ] },
    { name: 'Son tırmanış', width: 6000, items: [
      gap(500, 140), spike(850, 3), enemy(1200, 100, 110), saw(1600, 130, 140), gap(1950, 150),
      shield(2200), mover(2450, 340, 110), enemy(3150, 120, 120, 0.85), gap(3500, 150),
      saw(3850, 110, 150), spike(4200, 3), enemy(4600, 110, 120), mover(4950, 300, 110),
      saw(5500, 120, 150), spike(5750, 2)
    ] }
  ];
})();
