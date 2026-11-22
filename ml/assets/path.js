// The full learning path. L0 to L8 are live. Lesson pages live at /ml/<slug>/.

export const PATH = [
  {
    level: 'L0',
    name: 'Start here',
    lessons: [{ slug: 'what-is-a-model', title: 'What is a model?' }],
  },
  {
    level: 'L1',
    name: 'Data & intuition',
    lessons: [
      { slug: 'data-as-numbers', title: 'Data as numbers' },
      { slug: 'centre-and-spread', title: 'Centre and spread' },
      { slug: 'measuring-error', title: 'Measuring error' },
      { slug: 'slopes', title: 'Slopes and derivatives' },
    ],
  },
  {
    level: 'L2',
    name: 'Learning from data',
    lessons: [
      { slug: 'linear-regression', title: 'Linear regression' },
      { slug: 'gradient-descent', title: 'Gradient descent' },
      { slug: 'loss-surface', title: 'Many features and the loss surface' },
      { slug: 'train-test', title: 'Train, validate, test' },
      { slug: 'overfitting', title: 'Overfitting and regularisation' },
    ],
  },
  {
    level: 'L3',
    name: 'Classic ML',
    lessons: [
      { slug: 'k-nearest-neighbours', title: 'k-nearest neighbours' },
      { slug: 'logistic-regression', title: 'Logistic regression' },
      { slug: 'naive-bayes', title: 'Naive Bayes' },
      { slug: 'support-vector-machines', title: 'Support vector machines' },
      { slug: 'decision-trees', title: 'Decision trees' },
      { slug: 'random-forests', title: 'Bagging and random forests' },
      { slug: 'gradient-boosting', title: 'Gradient boosting' },
      { slug: 'k-means', title: 'k-means clustering' },
      { slug: 'pca', title: 'Principal component analysis' },
    ],
  },
  {
    level: 'L4',
    name: 'Deep learning',
    lessons: [
      { slug: 'neurons', title: 'The artificial neuron' },
      { slug: 'hidden-layers', title: 'Hidden layers: bending the boundary' },
      { slug: 'backpropagation', title: 'Backpropagation' },
      { slug: 'training-networks', title: 'Training a network' },
      { slug: 'optimisers', title: 'Optimisers: momentum and Adam' },
      { slug: 'deep-networks', title: 'Going deeper: vanishing gradients' },
      { slug: 'convolutions', title: 'Convolutions' },
      { slug: 'cnns', title: 'Convolutional networks' },
      { slug: 'rnns', title: 'Recurrent networks' },
    ],
  },
  {
    level: 'L5',
    name: 'Modern AI',
    lessons: [
      { slug: 'tokens', title: 'Tokens: text as numbers' },
      { slug: 'embeddings', title: 'Embeddings: words as points' },
      { slug: 'language-models', title: 'Predicting the next token' },
      { slug: 'attention', title: 'Attention' },
      { slug: 'transformers', title: 'Transformers' },
      { slug: 'llms', title: 'Large language models, in miniature' },
      { slug: 'generative-models', title: 'Generative models' },
      { slug: 'diffusion', title: 'Diffusion: from noise to data' },
    ],
  },
  {
    level: 'L6',
    name: 'Agents',
    lessons: [
      { slug: 'agents', title: 'What is an agent?' },
      { slug: 'agent-tools', title: 'Tools' },
      { slug: 'agent-loop', title: 'The loop and when to stop' },
      { slug: 'agent-memory', title: 'Memory' },
      { slug: 'agent-mistakes', title: 'Mistakes and limits' },
      { slug: 'build-an-agent', title: 'Build your own agent' },
    ],
  },
  {
    level: 'L7',
    name: 'Reinforcement learning',
    lessons: [
      { slug: 'rl-basics', title: 'Learning from reward' },
      { slug: 'bandits', title: 'Explore or exploit' },
      { slug: 'discounting', title: 'Rewards now and later' },
      { slug: 'q-learning', title: 'Q-learning' },
      { slug: 'policy-gradient', title: 'Learning a policy directly' },
      { slug: 'rl-language-models', title: 'Reward and language models' },
    ],
  },
  {
    level: 'L8',
    name: 'In practice',
    lessons: [
      { slug: 'evaluation', title: 'Choosing a metric' },
      { slug: 'calibration', title: 'Do the probabilities mean what they say?' },
      { slug: 'data-leakage', title: 'Leakage and honest scores' },
      { slug: 'interpretability', title: 'Explaining a model' },
      { slug: 'fairness', title: 'Fairness' },
      { slug: 'drift', title: 'When the world changes' },
      { slug: 'ml-project', title: 'A project, start to finish' },
    ],
  },
];

// The Toolkit is a side track, not part of the numbered path. Its navTitles
// are what the sidebar and search show, so they name no product; the longer
// title is for the lesson's own page.
export const TOOLKIT = {
  track: 'T',
  // Same field the levels carry, so findLesson(slug).level.level is never
  // undefined for a Toolkit lesson.
  level: 'T',
  name: 'Toolkit: Git',
  lessons: [
    { slug: 'git-save-points', title: 'Save points: commits', navTitle: 'Save points' },
    { slug: 'git-undo', title: 'See changes and undo them', navTitle: 'See and undo changes' },
    { slug: 'git-branches', title: 'Branches: try ideas safely', navTitle: 'Branches' },
    { slug: 'git-conflicts', title: 'Merge conflicts', navTitle: 'Merge conflicts' },
    { slug: 'git-remotes', title: 'GitHub and pull requests', navTitle: 'Remotes and pull requests' },
    { slug: 'git-ci', title: 'Automatic checks with GitHub Actions', navTitle: 'Automatic checks' },
    { slug: 'git-deploy', title: 'Deploy and release', navTitle: 'Deploy and release' },
  ],
};

export const TOTAL_LIVE = PATH.flatMap((l) => l.lessons).length;

// How many main-path lessons are done; Toolkit lessons never count here.
// isDone(slug) says whether a lesson is done.
export const mainDoneCount = (isDone) => PATH.flatMap((l) => l.lessons).filter((l) => isDone(l.slug)).length;

// How many Toolkit lessons are done; main-path lessons never count here.
export const toolkitDoneCount = (isDone) => TOOLKIT.lessons.filter((l) => isDone(l.slug)).length;

export const lessonHref = (slug) => `/ml/${slug}/`;

// Finds a lesson and its level by slug, or null.
export function findLesson(slug) {
  for (const level of PATH) {
    const i = level.lessons.findIndex((l) => l.slug === slug);
    if (i !== -1) return { level, lesson: level.lessons[i] };
  }
  const t = TOOLKIT.lessons.find((l) => l.slug === slug);
  return t ? { level: TOOLKIT, lesson: t } : null;
}

// The lesson after this one along the path (or along the Toolkit for a
// Toolkit lesson), or null at the end.
export function nextLesson(slug) {
  const t = TOOLKIT.lessons.findIndex((l) => l.slug === slug);
  if (t !== -1) return TOOLKIT.lessons[t + 1] || null;
  const all = PATH.flatMap((l) => l.lessons);
  const i = all.findIndex((l) => l.slug === slug);
  return i === -1 || i === all.length - 1 ? null : all[i + 1];
}

// The first lesson along the path that is not done, or null when all are.
// isDone(slug) says whether a lesson is done.
export function firstNotDone(isDone) {
  for (const level of PATH) {
    for (const lesson of level.lessons) if (!isDone(lesson.slug)) return lesson;
  }
  return null;
}

// The landing page's one start button. With no lesson done it starts at L0;
// part way through it continues at the first lesson not done; with every
// lesson done it offers L0 again. isDone(slug) says whether a lesson is done.
export function startLink(isDone) {
  const all = PATH.flatMap((level) => level.lessons);
  const first = all[0];
  const atStart = { label: `Start at L0: ${first.title}`, href: lessonHref(first.slug) };
  if (!all.some((l) => isDone(l.slug))) return atStart;
  const next = firstNotDone(isDone);
  if (!next) return { label: `Start again at L0: ${first.title}`, href: lessonHref(first.slug) };
  return { label: `Continue: ${next.title}`, href: lessonHref(next.slug) };
}
