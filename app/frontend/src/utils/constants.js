// Konstanta dasar kelas kondisi daun melati, mapping index model, dan ambang HSV

export const LEAF_CLASSES = {
  SEHAT: 'sehat',
  KERING: 'kering',
  MENGUNING: 'menguning',
};

// Urutan index output model sesuai folder dataset AJLCD-2025:
// 0: Cholorosis (menguning), 1: Dried Leaf (kering), 2: Healthy (sehat)
export const CLASS_INDEX_MAP = {
  0: LEAF_CLASSES.MENGUNING,
  1: LEAF_CLASSES.KERING,
  2: LEAF_CLASSES.SEHAT,
};

export const CLASS_METADATA = {
  sehat: {
    id: 'sehat',
    title: 'Sehat',
    subtitle: 'Klorofil optimal',
    badgeClass: 'badge-healthy',
    accentColor: '#157A4B',
    description:
      'Permukaan daun tampak hijau merata tanpa tanda klorosis maupun pengeringan jaringan.',
    recommendation:
      'Pertahankan jadwal penyiraman, pencahayaan matahari cukup, dan pemupukan seimbang.',
  },
  menguning: {
    id: 'menguning',
    title: 'Menguning',
    subtitle: 'Indikasi klorosis',
    badgeClass: 'badge-yellow',
    accentColor: '#A16207',
    description:
      'Tampak pergeseran rona hijau ke kuning yang menandakan penurunan kadar klorofil daun.',
    recommendation:
      'Periksa drainase media tanam, kecukupan unsur nitrogen atau zat besi, dan hindari genangan.',
  },
  kering: {
    id: 'kering',
    title: 'Kering',
    subtitle: 'Jaringan mengering',
    badgeClass: 'badge-brown',
    accentColor: '#9A4319',
    description:
      'Area kecokelatan mendominasi permukaan daun, menandakan jaringan mengering atau nekrosis.',
    recommendation:
      'Pangkas daun yang sudah mengering untuk mencegah penyebaran jamur dan cek kelembapan tanah.',
  },
};

export const DEFAULT_METHOD = 'random_forest';

export const CLASSIFIER_METHODS = [
  {
    id: 'random_forest',
    label: 'Random Forest (Pipeline Klasik)',
    shortLabel: 'Random Forest',
    note: 'Metode usulan: 26 fitur (persentase warna, histogram hue, dan bentuk region) dari pipeline 5 tahap.',
  },
  {
    id: 'svm_rbf',
    label: 'SVM RBF (Pipeline Klasik)',
    shortLabel: 'SVM RBF',
    note: 'Klasifikasi margin non-linear berbasis fitur citra daun.',
  },
  {
    id: 'mobilenet',
    label: 'MobileNetV3 (PyTorch .pth)',
    shortLabel: 'MobileNetV3',
    note: 'Pembanding deep learning (bukan metode utama). Tersedia bila berkas .pth ada di folder models/.',
  },
  {
    id: 'baseline_hsv',
    label: 'Segmentasi HSV (Aturan Warna)',
    shortLabel: 'Aturan HSV',
    note: 'Membandingkan proporsi piksel hijau, kuning, dan cokelat.',
  },
];

// Skala OpenCV HSV: H (0-179), S (0-255), V (0-255)
export const DEFAULT_HSV_THRESHOLDS = {
  s_min: 25,
  v_max_bg: 235,
  hue_brown: [0, 20],
  hue_yellow: [21, 35],
  hue_green: [36, 90],
};

export const HSV_PRESETS = [
  {
    id: 'default',
    label: 'Kertas Putih',
    params: { ...DEFAULT_HSV_THRESHOLDS },
  },
  {
    id: 'dim',
    label: 'Ruangan Redup',
    params: {
      s_min: 20,
      v_max_bg: 220,
      hue_brown: [0, 20],
      hue_yellow: [21, 35],
      hue_green: [36, 92],
    },
  },
  {
    id: 'bright',
    label: 'Cahaya Terang',
    params: {
      s_min: 35,
      v_max_bg: 245,
      hue_brown: [0, 20],
      hue_yellow: [21, 35],
      hue_green: [36, 90],
    },
  },
];

export const PHOTO_TIPS = [
  {
    title: 'Ambil lebih dekat',
    detail: 'Penuhi bingkai dengan permukaan daun melati agar pola warna terlihat jelas.',
  },
  {
    title: 'Cahaya alami',
    detail: 'Gunakan cahaya terang yang merata dan hindari bayangan tajam pada daun.',
  },
  {
    title: 'Latar polos terang',
    detail: 'Letakkan daun di atas kertas putih atau permukaan terang agar segmentasi akurat.',
  },
];

export const PIPELINE_STAGES_INFO = [
  {
    step: 1,
    key: 'preprocessed',
    title: 'Pra-pemrosesan',
    detail: 'Resize sisi 512 px, Gaussian blur 5×5, dan CLAHE pada kanal V.',
  },
  {
    step: 2,
    key: 'leaf_mask',
    title: 'Segmentasi HSV',
    detail: 'Pemisahan daun dari latar terang memakai ambang S dan V.',
  },
  {
    step: 3,
    key: 'color_zones',
    title: 'Zona Warna Daun',
    detail: 'Pemetaan piksel hijau, kuning klorosis, dan cokelat kering.',
  },
  {
    step: 4,
    key: 'region_overlay',
    title: 'Morfologi & Region',
    detail: 'Opening 3×3, closing 5×5, dan analisis region 8-tetangga.',
  },
];
