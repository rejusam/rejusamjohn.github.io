// Calendar files with one repeating all-day event: on each payday, or on each day. They hold no amounts.

import { dayAfter } from './money.js';

const stamp = (iso) => iso.replaceAll('-', '');

export function rule(frequency, day) {
  if (frequency === 'weekly') return 'FREQ=WEEKLY';
  if (frequency === 'fortnightly') return 'FREQ=WEEKLY;INTERVAL=2';
  if (frequency === 'fourweekly') return 'FREQ=WEEKLY;INTERVAL=4';
  // For the 29th to 31st, the last of these days that the month has.
  if (day > 28) return `FREQ=MONTHLY;BYMONTHDAY=${Array.from({ length: day - 27 }, (_, i) => 28 + i).join(',')};BYSETPOS=-1`;
  return `FREQ=MONTHLY;BYMONTHDAY=${day}`;
}

const lines = ({ uid, first, repeat, summary, now }) => [
  'BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//reju.nz//Edges First//EN', 'BEGIN:VEVENT',
  `UID:${uid}@reju.nz`,
  `DTSTAMP:${new Date(now).toISOString().replace(/[-:]|\.\d{3}/g, '')}`,
  `DTSTART;VALUE=DATE:${stamp(first)}`, `DTEND;VALUE=DATE:${stamp(dayAfter(first))}`,
  `RRULE:${repeat}`,
  `SUMMARY:${summary}`, 'URL:https://reju.nz/puzzles/edges-first/', 'TRANSP:TRANSPARENT',
  'END:VEVENT', 'END:VCALENDAR', '',
].join('\r\n');

export const dailyCalendar = ({ id, first, count, words = false, now }) =>
  lines({ uid: `${id}-daily`, first, repeat: `FREQ=DAILY;COUNT=${count}`, summary: words ? 'Open today’s crossword word' : 'Put in today’s jigsaw piece', now });

export function paydayCalendar({ id, frequency, startDate, first, count, words = false, now }) {
  return lines({ uid: id, first, repeat: `${rule(frequency, Number(startDate.slice(8)))};COUNT=${count}`, summary: words ? 'Payday: put money in the jar' : 'Payday: add to the jigsaw', now });
}
