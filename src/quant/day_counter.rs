// Copyright (c) 2026 the Sarita project authors
//
// day_counter.rs
// sarita_math::quant
//
// Proleptic Gregorian calendar date and financial day-count fraction conventions
// (Actual/360, Actual/365 Fixed, 30/360 US, 30/360 European, Actual/Actual ISDA).

use serde::{Deserialize, Serialize};

/// Timezone-independent proleptic Gregorian calendar date `(year, month, day)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CalendarDate {
    /// Gregorian year (e.g., `2026`).
    pub year: i32,
    /// Month in `1..=12`.
    pub month: u32,
    /// Day of month in `1..=days_in_month(year, month)`.
    pub day: u32,
}

impl CalendarDate {
    /// Constructs a validated `CalendarDate`. Returns `None` if `month` or `day` is invalid.
    #[must_use]
    pub const fn new(year: i32, month: u32, day: u32) -> Option<Self> {
        if month < 1 || month > 12 {
            return None;
        }
        let max_day = Self::days_in_month(year, month);
        if day < 1 || day > max_day {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Constructs a `CalendarDate`, clamping out-of-range month/day components if needed.
    #[must_use]
    pub const fn ymd(year: i32, month: u32, day: u32) -> Self {
        if let Some(date) = Self::new(year, month, day) {
            date
        } else {
            let m = if month < 1 {
                1
            } else if month > 12 {
                12
            } else {
                month
            };
            let max_d = Self::days_in_month(year, m);
            let d = if day < 1 {
                1
            } else if day > max_d {
                max_d
            } else {
                day
            };
            Self {
                year,
                month: m,
                day: d,
            }
        }
    }

    /// Returns `true` if `year` is a Gregorian leap year.
    #[must_use]
    pub const fn is_leap_year(year: i32) -> bool {
        (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
    }

    /// Returns the number of days in `month` (`1..=12`) of `year`.
    #[must_use]
    pub const fn days_in_month(year: i32, month: u32) -> u32 {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if Self::is_leap_year(year) {
                    29
                } else {
                    28
                }
            }
            _ => 0,
        }
    }

    /// Converts this date to days since 1970-01-01 using Howard Hinnant's civil-to-days algorithm.
    #[must_use]
    pub const fn days_since_epoch(self) -> i64 {
        let y = (self.year as i64) - if self.month <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let m = self.month as i64;
        let d = self.day as i64;
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    /// Constructs a `CalendarDate` from days since 1970-01-01 using Howard Hinnant's days-to-civil algorithm.
    #[must_use]
    pub const fn from_days_since_epoch(days: i64) -> Self {
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
        Self {
            year,
            month: m as u32,
            day: d as u32,
        }
    }

    /// Returns a new `CalendarDate` offset by `delta_days` calendar days.
    #[must_use]
    pub const fn add_days(self, delta_days: i64) -> Self {
        Self::from_days_since_epoch(self.days_since_epoch() + delta_days)
    }

    /// Gregorian weekday matching Foundation (`1 = Sunday, 2 = Monday, ..., 6 = Friday, 7 = Saturday`).
    #[must_use]
    pub const fn weekday(self) -> u32 {
        ((self.days_since_epoch() + 4).rem_euclid(7) + 1) as u32
    }
}

/// Supported financial day-count fraction conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DayCounterConvention {
    /// Actual/360: Actual elapsed days divided by 360 (Money Market / Treasury Bills).
    #[serde(rename = "Actual/360")]
    Actual360,
    /// Actual/365 Fixed: Actual elapsed days divided by 365.0.
    #[serde(rename = "Actual/365 (Fixed)")]
    Actual365Fixed,
    /// 30/360 US (Bond Basis): Each full month has 30 days, year has 360 days.
    #[serde(rename = "30/360 US")]
    Thirty360US,
    /// 30/360 European (Eurobond): 30 days per month, 360 days per year.
    #[serde(rename = "30/360 European")]
    Thirty360European,
    /// Actual/Actual (ISDA): Accounts for leap years in elapsed period proportionately.
    #[serde(rename = "Actual/Actual (ISDA)")]
    ActualActualISDA,
}

impl DayCounterConvention {
    /// Returns all supported conventions in canonical order.
    #[must_use]
    pub const fn all() -> [Self; 5] {
        [
            Self::Actual360,
            Self::Actual365Fixed,
            Self::Thirty360US,
            Self::Thirty360European,
            Self::ActualActualISDA,
        ]
    }
}

/// Computes elapsed day counts and year fractions between financial dates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DayCounter {
    /// Active day-count convention.
    pub convention: DayCounterConvention,
}

impl Default for DayCounter {
    fn default() -> Self {
        Self::new(DayCounterConvention::Actual365Fixed)
    }
}

impl DayCounter {
    /// Creates a new `DayCounter` with the given convention.
    #[must_use]
    pub const fn new(convention: DayCounterConvention) -> Self {
        Self { convention }
    }

    /// Computes the integer day count between `start` and `end`.
    #[must_use]
    pub const fn day_count(&self, start: CalendarDate, end: CalendarDate) -> i64 {
        match self.convention {
            DayCounterConvention::Actual360
            | DayCounterConvention::Actual365Fixed
            | DayCounterConvention::ActualActualISDA => {
                end.days_since_epoch() - start.days_since_epoch()
            }
            DayCounterConvention::Thirty360US => Self::day_count_thirty_360_us(start, end),
            DayCounterConvention::Thirty360European => {
                Self::day_count_thirty_360_european(start, end)
            }
        }
    }

    /// Computes the year fraction between `start` and `end` according to the convention.
    #[must_use]
    pub fn year_fraction(&self, start: CalendarDate, end: CalendarDate) -> f64 {
        let dc = self.day_count(start, end);
        match self.convention {
            DayCounterConvention::Actual360
            | DayCounterConvention::Thirty360US
            | DayCounterConvention::Thirty360European => (dc as f64) / 360.0,
            DayCounterConvention::Actual365Fixed => (dc as f64) / 365.0,
            DayCounterConvention::ActualActualISDA => {
                self.year_fraction_actual_actual_isda(start, end)
            }
        }
    }

    const fn day_count_thirty_360_us(start: CalendarDate, end: CalendarDate) -> i64 {
        let mut d1 = start.day as i64;
        let m1 = start.month as i64;
        let y1 = start.year as i64;

        let mut d2 = end.day as i64;
        let m2 = end.month as i64;
        let y2 = end.year as i64;

        if d1 == 31 {
            d1 = 30;
        }
        if d2 == 31 && d1 >= 30 {
            d2 = 30;
        }
        360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    }

    const fn day_count_thirty_360_european(start: CalendarDate, end: CalendarDate) -> i64 {
        let d1 = if start.day == 31 {
            30
        } else {
            start.day as i64
        };
        let d2 = if end.day == 31 { 30 } else { end.day as i64 };
        let m1 = start.month as i64;
        let m2 = end.month as i64;
        let y1 = start.year as i64;
        let y2 = end.year as i64;
        360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    }

    fn year_fraction_actual_actual_isda(self, start: CalendarDate, end: CalendarDate) -> f64 {
        // The year-splitting below assumes start <= end; keep the fraction antisymmetric.
        if end < start {
            return -self.year_fraction_actual_actual_isda(end, start);
        }
        let y1 = start.year;
        let y2 = end.year;

        if y1 == y2 {
            let days_in_year = if CalendarDate::is_leap_year(y1) {
                366.0
            } else {
                365.0
            };
            return (self.day_count(start, end) as f64) / days_in_year;
        }

        let jan1 = |year: i32| CalendarDate {
            year,
            month: 1,
            day: 1,
        };
        let year1_end = jan1(y1 + 1);
        let year2_start = jan1(y2);

        let d1 = self.day_count(start, year1_end) as f64;
        let days_in_y1 = if CalendarDate::is_leap_year(y1) {
            366.0
        } else {
            365.0
        };
        let mut fraction = d1 / days_in_y1;

        let d2 = self.day_count(year2_start, end) as f64;
        let days_in_y2 = if CalendarDate::is_leap_year(y2) {
            366.0
        } else {
            365.0
        };
        fraction += d2 / days_in_y2;

        if y2 > y1 + 1 {
            fraction += (y2 - y1 - 1) as f64;
        }
        fraction
    }
}
