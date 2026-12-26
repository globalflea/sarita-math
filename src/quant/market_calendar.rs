// Copyright (c) 2026 the Sarita project authors
//
// market_calendar.rs
// sarita_math::quant
//
// Business day adjustment conventions and NYSE / TARGET holiday calendars
// including Meeus/Jones/Butcher Easter Sunday, Good Friday, and Easter Monday.
//
// Derived from QuantLib, businessdayconvention.hpp, calendar.cpp and calendars/unitedstates.cpp in ql/time/ (https://github.com/lballabio/QuantLib),
// Copyright (C) 2000, 2001, 2002, 2003 RiskMap srl
// Copyright (C) 2003, 2004, 2005, 2006, 2007 StatPro Italia srl
// Copyright (C) 2004, 2005 Ferdinando Ametrano
// Copyright (C) 2004 Jeff Yu
// Copyright (C) 2006 Piter Dias
// Copyright (C) 2014 Paolo Mazzocchi
// Copyright (C) 2017 Peter Caspers
// Copyright (C) 2017 Oleg Kulkov
// Copyright (C) 2020 Leonardo Arcari
// Copyright (C) 2020 Kline s.r.l.
// Copyright (C) 2023 Skandinaviska Enskilda Banken AB (publ)
// Copyright (C) 2024 Dirk Eddelbuettel
// BSD-3-Clause (LICENSES/quantlib.txt).
// Changed: rewritten from C++ in Rust; Easter by formula, without the rules for early years and special closings.

use serde::{Deserialize, Serialize};

use super::day_counter::CalendarDate;

/// Business day adjustment conventions for rolling payment and settlement dates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BusinessDayConvention {
    /// Advance to the next business day.
    Following,
    /// Advance to the next business day unless it crosses into the next month, in which case roll back.
    ModifiedFollowing,
    /// Roll back to the previous business day.
    Preceding,
    /// Roll back to the previous business day unless it crosses into the prior month.
    ModifiedPreceding,
    /// Leave date unadjusted.
    Unadjusted,
}

/// Identifiers for major international exchange and financial market calendars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarketCalendarType {
    /// Saturdays and Sundays only (no exchange holidays).
    WeekendsOnly,
    /// New York Stock Exchange (NYSE) holiday schedule.
    Nyse,
    /// Trans-European Automated Real-time Gross Settlement Express Transfer (TARGET) schedule.
    Target,
}

/// Evaluates business days, exchange holidays, and rolls dates per financial conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketCalendar {
    /// Active exchange calendar identifier.
    pub calendar_type: MarketCalendarType,
}

impl Default for MarketCalendar {
    fn default() -> Self {
        Self::new(MarketCalendarType::Nyse)
    }
}

impl MarketCalendar {
    /// Creates a new `MarketCalendar`.
    #[must_use]
    pub const fn new(calendar_type: MarketCalendarType) -> Self {
        Self { calendar_type }
    }

    /// Determines if `date` falls on a Saturday (`7`) or Sunday (`1`).
    #[must_use]
    pub const fn is_weekend(&self, date: CalendarDate) -> bool {
        let w = date.weekday();
        w == 1 || w == 7
    }

    /// Determines if `date` is an observed exchange holiday (excluding weekends).
    #[must_use]
    pub const fn is_holiday(&self, date: CalendarDate) -> bool {
        if self.is_weekend(date) {
            return false;
        }
        match self.calendar_type {
            MarketCalendarType::WeekendsOnly => false,
            MarketCalendarType::Nyse => Self::is_nyse_holiday(date),
            MarketCalendarType::Target => Self::is_target_holiday(date),
        }
    }

    /// Determines if `date` is an active business day (`!is_weekend && !is_holiday`).
    #[must_use]
    pub const fn is_business_day(&self, date: CalendarDate) -> bool {
        !self.is_weekend(date) && !self.is_holiday(date)
    }

    /// Adjusts `date` according to `convention`.
    #[must_use]
    pub fn adjust(&self, date: CalendarDate, convention: BusinessDayConvention) -> CalendarDate {
        if convention == BusinessDayConvention::Unadjusted || self.is_business_day(date) {
            return date;
        }

        match convention {
            BusinessDayConvention::Following => {
                let mut current = date;
                while !self.is_business_day(current) {
                    current = current.add_days(1);
                }
                current
            }
            BusinessDayConvention::ModifiedFollowing => {
                let mut current = date;
                let original_month = date.month;
                while !self.is_business_day(current) {
                    current = current.add_days(1);
                }
                if current.month == original_month {
                    current
                } else {
                    self.adjust(date, BusinessDayConvention::Preceding)
                }
            }
            BusinessDayConvention::Preceding => {
                let mut current = date;
                while !self.is_business_day(current) {
                    current = current.add_days(-1);
                }
                current
            }
            BusinessDayConvention::ModifiedPreceding => {
                let mut current = date;
                let original_month = date.month;
                while !self.is_business_day(current) {
                    current = current.add_days(-1);
                }
                if current.month == original_month {
                    current
                } else {
                    self.adjust(date, BusinessDayConvention::Following)
                }
            }
            BusinessDayConvention::Unadjusted => date,
        }
    }

    /// Advances `date` by `business_days` (positive or negative) active business days.
    #[must_use]
    pub fn advance(&self, date: CalendarDate, business_days: i64) -> CalendarDate {
        let mut current = date;
        let step = if business_days >= 0 { 1 } else { -1 };
        let mut remaining = business_days.unsigned_abs();

        while remaining > 0 {
            current = current.add_days(step);
            if self.is_business_day(current) {
                remaining -= 1;
            }
        }
        current
    }

    const fn is_nyse_holiday(date: CalendarDate) -> bool {
        let (y, m, d, w) = (date.year, date.month, date.day, date.weekday());

        // New Year's Day (observed on Monday when it falls on Sunday). NYSE Rule 7.2: a Saturday
        // New Year's Day is *not* observed on the preceding Friday (Dec 31 stays a trading day).
        if (m == 1 && d == 1) || (m == 1 && d == 2 && w == 2) {
            return true;
        }
        // Martin Luther King Jr. Day (third Monday in January)
        if m == 1 && w == 2 && d >= 15 && d <= 21 {
            return true;
        }
        // Washington's Birthday / Presidents Day (third Monday in February)
        if m == 2 && w == 2 && d >= 15 && d <= 21 {
            return true;
        }
        // Good Friday
        let gf = Self::good_friday(y);
        if gf.year == y && gf.month == m && gf.day == d {
            return true;
        }
        // Memorial Day (last Monday in May)
        if m == 5 && w == 2 && d >= 25 {
            return true;
        }
        // Juneteenth (NYSE first observed it in 2022)
        if y >= 2022
            && ((m == 6 && d == 19)
                || (m == 6 && d == 20 && w == 2)
                || (m == 6 && d == 18 && w == 6))
        {
            return true;
        }
        // Independence Day (July 4, observed)
        if (m == 7 && d == 4) || (m == 7 && d == 5 && w == 2) || (m == 7 && d == 3 && w == 6) {
            return true;
        }
        // Labor Day (first Monday in September)
        if m == 9 && w == 2 && d >= 1 && d <= 7 {
            return true;
        }
        // Thanksgiving Day (fourth Thursday in November)
        if m == 11 && w == 5 && d >= 22 && d <= 28 {
            return true;
        }
        // Christmas Day (Dec 25, observed)
        if (m == 12 && d == 25) || (m == 12 && d == 26 && w == 2) || (m == 12 && d == 24 && w == 6)
        {
            return true;
        }
        false
    }

    const fn is_target_holiday(date: CalendarDate) -> bool {
        let (y, m, d) = (date.year, date.month, date.day);
        if ((m == 1 || m == 5) && d == 1) || (m == 12 && (d == 25 || d == 26)) {
            return true;
        }
        let gf = Self::good_friday(y);
        if gf.year == y && gf.month == m && gf.day == d {
            return true;
        }
        let em = Self::easter_monday(y);
        if em.year == y && em.month == m && em.day == d {
            return true;
        }
        false
    }

    /// Meeus / Jones / Butcher Gregorian Easter Sunday calculation.
    ///
    /// Euclidean division keeps every intermediate non-negative, so the result is always a
    /// valid March/April date (meaningful for Gregorian years >= 1583) and never panics.
    #[must_use]
    pub const fn easter_sunday(year: i32) -> CalendarDate {
        let a = year.rem_euclid(19);
        let b = year.div_euclid(100);
        let c = year.rem_euclid(100);
        let d = b.div_euclid(4);
        let e = b.rem_euclid(4);
        let f = (b + 8).div_euclid(25);
        let g = (b - f + 1).div_euclid(3);
        let h = (19 * a + b - d - g + 15).rem_euclid(30);
        let i = c / 4;
        let k = c % 4;
        let l = (32 + 2 * e + 2 * i - h - k).rem_euclid(7);
        let m = (a + 11 * h + 22 * l) / 451;
        // h + l - 7m + 114 lies in [107, 149]: month is 3 or 4 and the day is always valid.
        let month = ((h + l - 7 * m + 114) / 31) as u32;
        let day = (((h + l - 7 * m + 114) % 31) + 1) as u32;
        CalendarDate { year, month, day }
    }

    /// Good Friday (2 days before Easter Sunday).
    #[must_use]
    pub const fn good_friday(year: i32) -> CalendarDate {
        Self::easter_sunday(year).add_days(-2)
    }

    /// Easter Monday (1 day after Easter Sunday).
    #[must_use]
    pub const fn easter_monday(year: i32) -> CalendarDate {
        Self::easter_sunday(year).add_days(1)
    }
}
