// A calendar file with one repeating all-day event on each payday. It holds no amounts.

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

export function paydayCalendar({ id, frequency, startDate, first, count, now }) {
  const day = Number(startDate.slice(8));
  const next = dayAfter(first);
  return [
    'BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//reju.nz//Edges First//EN', 'BEGIN:VEVENT',
    `UID:${id}@reju.nz`,
    `DTSTAMP:${new Date(now).toISOString().replace(/[-:]|\.\d{3}/g, '')}`,
    `DTSTART;VALUE=DATE:${stamp(first)}`, `DTEND;VALUE=DATE:${stamp(next)}`,
    `RRULE:${rule(frequency, day)};COUNT=${count}`,
    'SUMMARY:Payday: add to the jigsaw', 'URL:https://reju.nz/puzzles/edges-first/', 'TRANSP:TRANSPARENT',
    'END:VEVENT', 'END:VCALENDAR', '',
  ].join('\r\n');
}
